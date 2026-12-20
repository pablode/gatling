//
// Copyright (C) 2019-2022 Pablo Delgado Krämer
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program. If not, see <https://www.gnu.org/licenses/>.
//

#include "MtlxMdlCodeGen.h"

#include "MtlxDocumentPatcher.h"

#include <MaterialXCore/Definition.h>
#include <MaterialXCore/Document.h>
#include <MaterialXCore/Library.h>
#include <MaterialXCore/Material.h>
#include <MaterialXFormat/File.h>
#include <MaterialXFormat/Util.h>
#include <MaterialXGenShader/DefaultColorManagementSystem.h>
#include <MaterialXGenShader/GenContext.h>
#include <MaterialXGenShader/GenOptions.h>
#include <MaterialXGenShader/Library.h>
#include <MaterialXGenShader/Shader.h>
#include <MaterialXGenShader/Util.h>
#include <MaterialXGenMdl/MdlShaderGenerator.h>
#include <gtl/gb/Log.h>

#include <algorithm>
#include <unordered_map>
#include <unordered_set>

#ifdef MC_TEST_EXECUTABLE
#include <doctest/doctest.h>
#include <functional>
#include <string_view>
#endif

namespace mx = MaterialX;

namespace
{
  using namespace gtl;

  bool _IsNodeInputModified(mx::NodePtr node, const char* inputName, mx::ValuePtr defaultValue)
  {
    if (node->getConnectedNode(inputName) != nullptr)
    {
      return true; // custom logic hooked up
    }

    mx::ValuePtr inputValue = node->getInputValue(inputName);
    if (!inputValue)
    {
      return false;
    }

    auto isApproxEqual = [](float a, float b) { return fabs(a - b) < 0.0001f; };

    if (inputValue->isA<float>() && defaultValue->isA<float>())
    {
      return !isApproxEqual(inputValue->asA<float>(), defaultValue->asA<float>());
    }

    if (inputValue->isA<mx::Color3>() && defaultValue->isA<mx::Color3>())
    {
      mx::Color3 value = inputValue->asA<mx::Color3>();
      mx::Color3 defaultColor = defaultValue->asA<mx::Color3>();

      return !isApproxEqual(value[0], defaultColor[0]) ||
             !isApproxEqual(value[1], defaultColor[1]) ||
             !isApproxEqual(value[2], defaultColor[2]);
    }

    if (inputValue->isA<int>() && defaultValue->isA<int>())
    {
      return inputValue->asA<int>() != defaultValue->asA<int>();
    }

    return false;
  }

  McOpacityClassification _ClassifySurfaceShaderOpacity(mx::TypedElementPtr element)
  {
    mx::NodePtr node = element->asA<mx::Node>();
    const std::string& category = node->getCategory();

    // Accurate detection for known uber-BSDFs
    if (category == "gltf_pbr")
    {
      mx::ValuePtr inputValue = node->getInputValue("alpha_mode");
      int alphaMode = (inputValue && inputValue->isA<int>()) ? inputValue->asA<int>() : 0;

      if (alphaMode == 1 /*MASK*/)
      {
        return McOpacityClassification::Cutout;
      }
      if (alphaMode == 2 /*BLEND*/ ||
          _IsNodeInputModified(node, "transmission", mx::Value::createValue(0.0f)))
      {
        return McOpacityClassification::Transparent;
      }

      return McOpacityClassification::Opaque;
    }
    else if (category == "UsdPreviewSurface")
    {
      bool opacityModified = _IsNodeInputModified(node, "opacity", mx::Value::createValue(1.0f));
      bool presenceMode = _IsNodeInputModified(node, "opacityMode", mx::Value::createValue(0 /* TRANSPARENT */));

      // A threshold or presence mode turns opacity into a cutout; otherwise it transmits.
      if (_IsNodeInputModified(node, "opacityThreshold", mx::Value::createValue(0.0f)) ||
          (presenceMode && opacityModified))
      {
        return McOpacityClassification::Cutout;
      }
      if (opacityModified)
      {
        return McOpacityClassification::Transparent;
      }

      return McOpacityClassification::Opaque;
    }
    else if (category == "standard_surface")
    {
      if (_IsNodeInputModified(node, "transmission", mx::Value::createValue(0.0f)) ||
          _IsNodeInputModified(node, "subsurface", mx::Value::createValue(0.0f)))
      {
        return McOpacityClassification::Transparent;
      }
      if (_IsNodeInputModified(node, "opacity", mx::Value::createValue(mx::Color3(1.0f))))
      {
        return McOpacityClassification::Cutout;
      }
      return McOpacityClassification::Opaque;
    }
    else if (category == "open_pbr_surface")
    {
      if (_IsNodeInputModified(node, "transmission_weight", mx::Value::createValue(0.0f)) ||
          _IsNodeInputModified(node, "subsurface_weight", mx::Value::createValue(0.0f)))
      {
        return McOpacityClassification::Transparent;
      }
      if (_IsNodeInputModified(node, "geometry_opacity", mx::Value::createValue(1.0f)))
      {
        return McOpacityClassification::Cutout;
      }
      return McOpacityClassification::Opaque;
    }

    // Use MaterialX helper function as fallback and assume worst case (not accurate, has false positives)
    return mx::isTransparentSurface(element) ? McOpacityClassification::Transparent : McOpacityClassification::Opaque;
  }

  bool _HasDocumentTimeNode(mx::DocumentPtr doc)
  {
    for (mx::NodeGraphPtr graph : doc->getNodeGraphs())
    {
      if (graph->getActiveSourceUri() != doc->getSourceUri())
      {
        continue;
      }

      for (auto treeIt = graph->traverseTree(); treeIt != mx::TreeIterator::end(); ++treeIt)
      {
        mx::ElementPtr elem = treeIt.getElement();

        mx::NodePtr node = elem->asA<mx::Node>();
        if (!node)
        {
          continue;
        }

        const mx::string& category = node->getCategory();
        if (category == "time")
        {
          return true;
        }
      }
    }

    return false;
  }

  uint32_t _PopCount(uint8_t mask)
  {
    uint32_t count = 0;
    for (uint32_t i = 0; i < 4; i++)
    {
      count += (mask >> i) & 1u;
    }
    return count;
  }

  uint8_t _GetTypeChannelMask(const std::string& type)
  {
    if (type == "float" || type == "integer" || type == "boolean")
    {
      return 0x1;
    }
    if (type == "vector2")
    {
      return 0x3;
    }
    if (type == "color3" || type == "vector3")
    {
      return 0x7;
    }
    return 0xF;
  }

  std::string _NormalizeImagePath(std::string path)
  {
    std::replace(path.begin(), path.end(), '\\', '/');

#ifdef _WIN32
    // HdMtlx emits Windows drive paths as "/C/Users/..." without a colon.
    if (path.size() >= 3 && path[0] == '/' &&
        ((path[1] >= 'A' && path[1] <= 'Z') || (path[1] >= 'a' && path[1] <= 'z')) &&
        path[2] == '/')
    {
      path.erase(0, 1);
      path.insert(1, ":");
    }
    else if (path.size() > 2 && path[0] == '/' && path[2] == ':')
    {
      path.erase(0, 1);
    }
#endif

    return path;
  }

  struct _UpstreamPort
  {
    mx::NodePtr node;
    std::string outputName;
  };

  struct _ImageMetadataAnalysis
  {
    McImageMetadataMap& metadata;
    std::unordered_set<const mx::Node*> activeNodes;
  };

  _UpstreamPort _ResolvePort(mx::PortElementPtr port, int depth = 0)
  {
    if (!port || depth > 16)
    {
      return {};
    }

    const mx::string& nodeGraphName = port->getNodeGraphString();
    if (!nodeGraphName.empty())
    {
      mx::DocumentPtr doc = port->getDocument();
      mx::NodeGraphPtr nodeGraph = doc ? doc->getNodeGraph(nodeGraphName) : nullptr;
      if (!nodeGraph)
      {
        return {};
      }

      mx::OutputPtr output;
      const mx::string& outputString = port->getOutputString();
      if (!outputString.empty())
      {
        output = nodeGraph->getOutput(outputString);
      }
      else if (!nodeGraph->getOutputs().empty())
      {
        output = nodeGraph->getOutputs()[0];
      }

      return _ResolvePort(output, depth + 1);
    }

    mx::NodePtr node = port->getConnectedNode();
    if (!node)
    {
      return {};
    }

    return { node, port->getOutputString() };
  }

  std::string _GetNodeOutputType(mx::ConstNodePtr node, const std::string& outputName)
  {
    mx::NodeDefPtr nodeDef = node->getNodeDef();
    if (nodeDef)
    {
      mx::OutputPtr output;
      if (!outputName.empty())
      {
        output = nodeDef->getOutput(outputName);
      }
      else if (!nodeDef->getOutputs().empty())
      {
        output = nodeDef->getOutputs()[0];
      }

      if (output)
      {
        return output->getType();
      }
    }

    return node->getType();
  }

  std::string _GetInputType(mx::InputPtr input, const _UpstreamPort& upstream)
  {
    if (!input->getType().empty())
    {
      return input->getType();
    }
    if (upstream.node)
    {
      return _GetNodeOutputType(upstream.node, upstream.outputName);
    }
    return "";
  }

  void _MergeImageMetadata(McImageMetadataMap& metadata, const std::string& path, uint8_t usedChannels)
  {
    std::string key = _NormalizeImagePath(path);
    auto [it, inserted] = metadata.try_emplace(key, McImageMetadata{ .usedChannels = usedChannels });
    if (inserted)
    {
      return;
    }

    McImageMetadata& entry = it->second;

    if (entry.usedChannels == 0xFF || usedChannels == 0xFF)
    {
      entry.usedChannels = 0xFF;
    }
    else
    {
      entry.usedChannels |= usedChannels;
    }
  }

  void _AnalyzeNodeOutput(mx::NodePtr node, const std::string& outputName, uint8_t mask,
                          _ImageMetadataAnalysis& analysis);

  void _AnalyzeInputPort(mx::PortElementPtr port, uint8_t mask, _ImageMetadataAnalysis& analysis)
  {
    if (!port || mask == 0)
    {
      return;
    }

    _UpstreamPort upstream = _ResolvePort(port);
    if (!upstream.node)
    {
      return;
    }

    _AnalyzeNodeOutput(upstream.node, upstream.outputName, mask, analysis);
  }

  int _GetOutputIndex(mx::ConstNodePtr node, const std::string& outputName)
  {
    mx::NodeDefPtr nodeDef = node->getNodeDef();
    if (nodeDef)
    {
      std::vector<mx::OutputPtr> outputs = nodeDef->getOutputs();
      for (size_t i = 0; i < outputs.size(); i++)
      {
        if (outputs[i]->getName() == outputName)
        {
          return int(i);
        }
      }
    }

    if (outputName.empty())
    {
      return 0;
    }

    switch (outputName.back())
    {
    case 'r':
    case 'x':
      return 0;
    case 'g':
    case 'y':
      return 1;
    case 'b':
    case 'z':
      return 2;
    case 'a':
    case 'w':
      return 3;
    default:
      return 0;
    }
  }

  void _AddImageFile(McImageMetadataMap& metadata, mx::InputPtr fileInput, uint8_t usedChannels)
  {
    if (!fileInput || !fileInput->hasValueString())
    {
      return;
    }

    const std::string& path = fileInput->getValueString();
    if (path.empty())
    {
      return;
    }

    _MergeImageMetadata(metadata, path, usedChannels);
  }

  bool _IsComponentWiseCategory(const std::string& category)
  {
    static const std::unordered_set<std::string> COMPONENT_WISE_CATEGORIES = {
      "add", "subtract", "multiply", "divide", "modulo", "power",
      "min", "max", "clamp", "absval", "floor", "ceil", "round",
      "sin", "cos", "tan", "asin", "acos", "atan", "atan2",
      "sqrt", "invert", "sign", "saturate", "smoothstep", "remap",
      "mix", "ifgreater", "ifgreatereq", "ifequal", "switch"
    };
    return COMPONENT_WISE_CATEGORIES.count(category) > 0;
  }

  void _AnalyzeNodeOutputImpl(mx::NodePtr node, const std::string& outputName, uint8_t mask,
                              _ImageMetadataAnalysis& analysis)
  {
    const mx::string& category = node->getCategory();
    std::string type = _GetNodeOutputType(node, outputName);
    uint8_t outputMask = _GetTypeChannelMask(type);
    uint8_t effectiveMask = mask & outputMask;

    if (effectiveMask == 0)
    {
      return;
    }

    if (category == "image" || category == "tiledimage" || category == "UsdUVTexture")
    {
      _AddImageFile(analysis.metadata, node->getActiveInput("file"), effectiveMask);
      return;
    }

    if (category == "latlongimage" || category == "hextiledimage")
    {
      _AddImageFile(analysis.metadata, node->getActiveInput("file"), outputMask);
      return;
    }

    if (category == "triplanarprojection")
    {
      _AddImageFile(analysis.metadata, node->getActiveInput("filex"), outputMask);
      _AddImageFile(analysis.metadata, node->getActiveInput("filey"), outputMask);
      _AddImageFile(analysis.metadata, node->getActiveInput("filez"), outputMask);
      return;
    }

    if (category == "hextilednormalmap" || category == "gltf_normalmap")
    {
      _AddImageFile(analysis.metadata, node->getActiveInput("file"), outputMask);
      return;
    }

    if (category == "normalmap")
    {
      _AnalyzeInputPort(node->getActiveInput("in"), _GetTypeChannelMask("vector3"), analysis);

      for (mx::InputPtr input : node->getActiveInputs())
      {
        if (input->getName() == "in")
        {
          continue;
        }

        _AnalyzeInputPort(input, _GetTypeChannelMask(input->getType()), analysis);
      }
      return;
    }

    if (category == "extract")
    {
      int index = 0;
      mx::ValuePtr indexValue = node->getInputValue("index");
      if (indexValue && indexValue->isA<int>())
      {
        index = indexValue->asA<int>();
      }
      if (index < 0 || index > 3)
      {
        index = 0;
      }

      _AnalyzeInputPort(node->getActiveInput("in"), uint8_t(1u << index), analysis);
      return;
    }

    if (category == "separate2" || category == "separate3" || category == "separate4")
    {
      int index = _GetOutputIndex(node, outputName);
      if (index < 0 || index > 3)
      {
        index = 0;
      }

      _AnalyzeInputPort(node->getActiveInput("in"), uint8_t(1u << index), analysis);
      return;
    }

    if (category == "combine2" || category == "combine3" || category == "combine4")
    {
      int inputCount = category == "combine2" ? 2 : (category == "combine3" ? 3 : 4);
      int offset = 0;

      for (int i = 1; i <= inputCount; i++)
      {
        std::string inputName = "in" + std::to_string(i);
        mx::InputPtr input = node->getActiveInput(inputName);
        if (!input)
        {
          continue;
        }

        _UpstreamPort upstream = _ResolvePort(input);
        std::string inputType = _GetInputType(input, upstream);
        uint8_t inputMask = _GetTypeChannelMask(inputType);
        uint32_t componentCount = _PopCount(inputMask);

        uint8_t requestedMask = uint8_t((mask >> offset) & inputMask);
        if (requestedMask != 0 && upstream.node)
        {
          _AnalyzeNodeOutput(upstream.node, upstream.outputName, requestedMask, analysis);
        }

        offset += int(componentCount);
      }
      return;
    }

    if (category == "convert")
    {
      mx::InputPtr input = node->getActiveInput("in");
      if (!input)
      {
        return;
      }

      _UpstreamPort upstream = _ResolvePort(input);
      std::string inputType = _GetInputType(input, upstream);
      uint8_t inputMask = _GetTypeChannelMask(inputType);

      uint32_t inputComponentCount = _PopCount(inputMask);
      uint32_t outputComponentCount = _PopCount(outputMask);
      uint8_t requestedMask = (inputComponentCount > 1 && outputComponentCount == 1)
        ? inputMask
        : uint8_t(mask & inputMask);

      if (upstream.node && requestedMask != 0)
      {
        _AnalyzeNodeOutput(upstream.node, upstream.outputName, requestedMask, analysis);
      }
      return;
    }

    bool isComponentWise = _IsComponentWiseCategory(category);
    uint32_t outputComponentCount = _PopCount(outputMask);

    for (mx::InputPtr input : node->getActiveInputs())
    {
      _UpstreamPort upstream = _ResolvePort(input);
      if (!upstream.node)
      {
        continue;
      }

      std::string inputType = _GetInputType(input, upstream);
      uint8_t inputMask = _GetTypeChannelMask(inputType);
      uint32_t inputComponentCount = _PopCount(inputMask);
      uint8_t requestedMask = inputMask;

      if (isComponentWise)
      {
        if (inputComponentCount == 1)
        {
          requestedMask = 0x1;
        }
        else if (inputComponentCount == outputComponentCount)
        {
          requestedMask = uint8_t(mask & inputMask);
        }
      }

      if (requestedMask != 0)
      {
        _AnalyzeNodeOutput(upstream.node, upstream.outputName, requestedMask, analysis);
      }
    }
  }

  void _AnalyzeNodeOutput(mx::NodePtr node, const std::string& outputName, uint8_t mask,
                          _ImageMetadataAnalysis& analysis)
  {
    if (!node || mask == 0)
    {
      return;
    }

    if (!analysis.activeNodes.insert(node.get()).second)
    {
      return;
    }

    _AnalyzeNodeOutputImpl(node, outputName, mask, analysis);
    analysis.activeNodes.erase(node.get());
  }

  void _ExtractImageMetadata(mx::TypedElementPtr element, McImageMetadataMap& metadata)
  {
    metadata.clear();

    mx::NodePtr node = element ? element->asA<mx::Node>() : nullptr;
    if (!node)
    {
      return;
    }

    _ImageMetadataAnalysis analysis{ metadata, {} };
    _AnalyzeNodeOutput(node, "", 0x0F, analysis);
  }

  mx::TypedElementPtr _FindSurfaceShaderElement(mx::DocumentPtr doc, const char* name)
  {
    // Find material in document
    auto materialNodes = doc->getMaterialNodes();

    if (materialNodes.size() != 1)
    {
      // HdMtlx generates a new document for each material; there should be a single material
      GB_ERROR("unexpected material count in mtlx document for material {}", name);
      return nullptr;
    }

    mx::NodePtr materialNode = materialNodes[0];

    // Extract surface shader node
    auto surfaceShaderNodes = mx::getShaderNodes(materialNode, mx::SURFACE_SHADER_TYPE_STRING);

    mx::TypedElementPtr renderableElement = materialNode;
    if (!surfaceShaderNodes.empty())
    {
      renderableElement = *surfaceShaderNodes.begin();

      if (surfaceShaderNodes.size() > 1)
      {
        GB_WARN("found multiple surface shaders for material {}; choosing first", name);
      }
    }

    mx::ElementPtr surfaceElement = doc->getDescendant(renderableElement->getNamePath());
    if (!surfaceElement)
    {
      GB_WARN("could not find surface shader for material {}", name);
      return nullptr;
    }

    GB_DEBUG("found surface shader: {}", surfaceElement->getName());
    return surfaceElement->asA<mx::TypedElement>();
  }
}

namespace gtl
{
  McMtlxMdlCodeGen::McMtlxMdlCodeGen(const mx::DocumentPtr mtlxStdLib, const std::string& customNodesPath)
  {
    // Init shadergen.
    m_shaderGen = mx::MdlShaderGenerator::create();
    std::string target = m_shaderGen->getTarget();

    // Import stdlib.
    m_baseDoc = mx::createDocument();
    m_baseDoc->importLibrary(mtlxStdLib);

    // Color management.
    mx::DefaultColorManagementSystemPtr colorSystem = mx::DefaultColorManagementSystem::create(target);
    colorSystem->loadLibrary(m_baseDoc);
    m_shaderGen->setColorManagementSystem(colorSystem);

    // Unit management.
    mx::UnitSystemPtr unitSystem = mx::UnitSystem::create(target);
    unitSystem->loadLibrary(m_baseDoc);

    mx::UnitConverterRegistryPtr unitRegistry = mx::UnitConverterRegistry::create();
    mx::UnitTypeDefPtr distanceTypeDef = m_baseDoc->getUnitTypeDef("distance");
    unitRegistry->addUnitConverter(distanceTypeDef, mx::LinearUnitConverter::create(distanceTypeDef));
    mx::UnitTypeDefPtr angleTypeDef = m_baseDoc->getUnitTypeDef("angle");
    unitRegistry->addUnitConverter(angleTypeDef, mx::LinearUnitConverter::create(angleTypeDef));

    unitSystem->setUnitConverterRegistry(unitRegistry);
    m_shaderGen->setUnitSystem(unitSystem);

    m_docPatcher = std::make_shared<McMtlxDocumentPatcher>(mtlxStdLib, customNodesPath);
  }

  bool McMtlxMdlCodeGen::translate(std::string_view mtlxStr, const char* name, std::string& mdlSrc, std::string& subIdentifier, McOpacityClassification& opacityClass, bool& isAnimated, bool usdPreviewSurfacePresenceOverride, McImageMetadataMap& imageMetadataByPath)
  {
    try
    {
      mx::DocumentPtr doc = mx::createDocument();
#if MATERIALX_VERSION >= 13900
      doc->setDataLibrary(m_baseDoc);
#else
      doc->importLibrary(m_baseDoc);
#endif
      mx::readFromXmlString(doc, mtlxStr.data());

      return translate(doc, name, mdlSrc, subIdentifier, opacityClass, isAnimated, usdPreviewSurfacePresenceOverride, imageMetadataByPath);
    }
    catch (const std::exception& ex)
    {
      GB_ERROR("exception creating MaterialX document: {}", ex.what());
      return false;
    }
  }

  bool McMtlxMdlCodeGen::translate(const MaterialX::DocumentPtr mtlxDoc, const char* name, std::string& mdlSrc, std::string& subIdentifier, McOpacityClassification& opacityClass, bool& isAnimated, bool usdPreviewSurfacePresenceOverride, McImageMetadataMap& imageMetadataByPath)
  {
    imageMetadataByPath.clear();

    // Don't cache the context because it is thread-local.
    mx::GenContext context(m_shaderGen);

    mx::GenOptions& contextOptions = context.getOptions();
    contextOptions.targetDistanceUnit = "meter";
    contextOptions.targetColorSpaceOverride = "lin_rec709";

    mx::ShaderPtr shader = nullptr;
    try
    {
      mx::DocumentPtr patchedDoc = m_docPatcher->patch(mtlxDoc, usdPreviewSurfacePresenceOverride);

      if (getenv("GTL_DUMP_MTLX"))
      {
        std::string mtlxSrc = mx::writeToXmlString(patchedDoc);
        GB_LOG("MaterialX source: \n{}", mtlxSrc);
      }

      mx::TypedElementPtr element = _FindSurfaceShaderElement(patchedDoc, name);
      if (!element)
      {
        GB_ERROR("generation failed: surface shader not found");
        return false;
      }

      _ExtractImageMetadata(element, imageMetadataByPath);

      subIdentifier = element->getName();
      opacityClass = _ClassifySurfaceShaderOpacity(element);
      isAnimated = _HasDocumentTimeNode(patchedDoc);
      shader = m_shaderGen->generate(subIdentifier, element, context);
    }
    catch (const std::exception& ex)
    {
      GB_ERROR("exception generating MDL code: {}", ex.what());
    }

    if (!shader)
    {
      return false;
    }

    mx::ShaderStage pixelStage = shader->getStage(mx::Stage::PIXEL);
    mdlSrc = pixelStage.getSourceCode();

    if (getenv("GTL_DUMP_MDL"))
    {
      GB_LOG("MDL source: \n{}", mdlSrc);
    }

    return true;
  }
}

#ifdef MC_TEST_EXECUTABLE
namespace
{
  TEST_CASE("MtlxMdlCodeGen.ClassifySurfaceShaderOpacity")
  {
    struct ClassificationCase
    {
      std::string_view baseName;
      std::string_view testName;
      std::function<mx::NodePtr(mx::DocumentPtr)> createShader;
      McOpacityClassification expected;
    };

    const static ClassificationCase testCases[] = {
      // UsdPreviewSurface
      { "UsdPreviewSurface", "default", [](mx::DocumentPtr doc) {
          return doc->addNode("UsdPreviewSurface", "S", mx::SURFACE_SHADER_TYPE_STRING);
        }, McOpacityClassification::Opaque },
      { "UsdPreviewSurface", "opaque", [](mx::DocumentPtr doc) {
          auto node = doc->addNode("UsdPreviewSurface", "S", mx::SURFACE_SHADER_TYPE_STRING);
          node->setInputValue("opacity", 1.0f);
          return node;
        }, McOpacityClassification::Opaque },
      { "UsdPreviewSurface", "blend", [](mx::DocumentPtr doc) {
          auto node = doc->addNode("UsdPreviewSurface", "S", mx::SURFACE_SHADER_TYPE_STRING);
          node->setInputValue("opacity", 0.5f);
          return node;
        }, McOpacityClassification::Transparent },
      { "UsdPreviewSurface", "connected opacity", [](mx::DocumentPtr doc) {
          auto constant = doc->addNode("constant", "C", "float");
          constant->setInputValue("value", 0.5f);
          auto node = doc->addNode("UsdPreviewSurface", "S", mx::SURFACE_SHADER_TYPE_STRING);
          node->setConnectedNode("opacity", constant);
          return node;
        }, McOpacityClassification::Transparent },
      { "UsdPreviewSurface", "cutout", [](mx::DocumentPtr doc) {
          auto node = doc->addNode("UsdPreviewSurface", "S", mx::SURFACE_SHADER_TYPE_STRING);
          node->setInputValue("opacity", 0.5f);
          node->setInputValue("opacityThreshold", 0.5f);
          return node;
        }, McOpacityClassification::Cutout },
      { "UsdPreviewSurface", "presence", [](mx::DocumentPtr doc) {
          auto node = doc->addNode("UsdPreviewSurface", "S", mx::SURFACE_SHADER_TYPE_STRING);
          node->setInputValue("opacity", 0.5f);
          node->setInputValue("opacityMode", 1);
          return node;
        }, McOpacityClassification::Cutout },
      { "UsdPreviewSurface", "presence opaque", [](mx::DocumentPtr doc) {
          auto node = doc->addNode("UsdPreviewSurface", "S", mx::SURFACE_SHADER_TYPE_STRING);
          node->setInputValue("opacityMode", 1);
          return node;
        }, McOpacityClassification::Opaque },

      // standard_surface
      { "standard_surface", "opaque", [](mx::DocumentPtr doc) {
          auto node = doc->addNode("standard_surface", "S", mx::SURFACE_SHADER_TYPE_STRING);
          node->setInputValue("opacity", mx::Color3(1.0f));
          return node;
        }, McOpacityClassification::Opaque },
      { "standard_surface", "blend", [](mx::DocumentPtr doc) {
          auto node = doc->addNode("standard_surface", "S", mx::SURFACE_SHADER_TYPE_STRING);
          node->setInputValue("opacity", mx::Color3(0.5f));
          return node;
        }, McOpacityClassification::Cutout },
      { "standard_surface", "connected opacity", [](mx::DocumentPtr doc) {
          auto constant = doc->addNode("constant", "C", "color3");
          constant->setInputValue("value", mx::Color3(1.0f));
          auto node = doc->addNode("standard_surface", "S", mx::SURFACE_SHADER_TYPE_STRING);
          node->setConnectedNode("opacity", constant);
          return node;
        }, McOpacityClassification::Cutout },
      { "standard_surface", "transmission", [](mx::DocumentPtr doc) {
          auto node = doc->addNode("standard_surface", "S", mx::SURFACE_SHADER_TYPE_STRING);
          node->setInputValue("transmission", 1.0f);
          return node;
        }, McOpacityClassification::Transparent },
      { "standard_surface", "subsurface", [](mx::DocumentPtr doc) {
          auto node = doc->addNode("standard_surface", "S", mx::SURFACE_SHADER_TYPE_STRING);
          node->setInputValue("subsurface", 1.0f);
          return node;
        }, McOpacityClassification::Transparent },
      { "standard_surface", "opaque opacity with transmission", [](mx::DocumentPtr doc) {
          auto node = doc->addNode("standard_surface", "S", mx::SURFACE_SHADER_TYPE_STRING);
          node->setInputValue("opacity", mx::Color3(1.0f));
          node->setInputValue("transmission", 1.0f);
          return node;
        }, McOpacityClassification::Transparent },

      // gltf_pbr
      { "gltf_pbr", "opaque", [](mx::DocumentPtr doc) {
          auto node = doc->addNode("gltf_pbr", "S", mx::SURFACE_SHADER_TYPE_STRING);
          node->setInputValue("alpha_mode", 0);
          return node;
        }, McOpacityClassification::Opaque },
      { "gltf_pbr", "mask", [](mx::DocumentPtr doc) {
          auto node = doc->addNode("gltf_pbr", "S", mx::SURFACE_SHADER_TYPE_STRING);
          node->setInputValue("alpha_mode", 1);
          return node;
        }, McOpacityClassification::Cutout },
      { "gltf_pbr", "blend", [](mx::DocumentPtr doc) {
          auto node = doc->addNode("gltf_pbr", "S", mx::SURFACE_SHADER_TYPE_STRING);
          node->setInputValue("alpha_mode", 2);
          return node;
        }, McOpacityClassification::Transparent },
      { "gltf_pbr", "transmission", [](mx::DocumentPtr doc) {
          auto node = doc->addNode("gltf_pbr", "S", mx::SURFACE_SHADER_TYPE_STRING);
          node->setInputValue("transmission", 1.0f);
          return node;
        }, McOpacityClassification::Transparent },

      // open_pbr_surface
      { "open_pbr_surface", "opaque", [](mx::DocumentPtr doc) {
          auto node = doc->addNode("open_pbr_surface", "S", mx::SURFACE_SHADER_TYPE_STRING);
          node->setInputValue("geometry_opacity", 1.0f);
          return node;
        }, McOpacityClassification::Opaque },
      { "open_pbr_surface", "blend", [](mx::DocumentPtr doc) {
          auto node = doc->addNode("open_pbr_surface", "S", mx::SURFACE_SHADER_TYPE_STRING);
          node->setInputValue("geometry_opacity", 0.5f);
          return node;
        }, McOpacityClassification::Cutout },
      { "open_pbr_surface", "connected opacity", [](mx::DocumentPtr doc) {
          auto constant = doc->addNode("constant", "C", "float");
          constant->setInputValue("value", 0.5f);
          auto node = doc->addNode("open_pbr_surface", "S", mx::SURFACE_SHADER_TYPE_STRING);
          node->setConnectedNode("geometry_opacity", constant);
          return node;
        }, McOpacityClassification::Cutout },
      { "open_pbr_surface", "transmission", [](mx::DocumentPtr doc) {
          auto node = doc->addNode("open_pbr_surface", "S", mx::SURFACE_SHADER_TYPE_STRING);
          node->setInputValue("transmission_weight", 1.0f);
          return node;
        }, McOpacityClassification::Transparent },
      { "open_pbr_surface", "subsurface", [](mx::DocumentPtr doc) {
          auto node = doc->addNode("open_pbr_surface", "S", mx::SURFACE_SHADER_TYPE_STRING);
          node->setInputValue("subsurface_weight", 1.0f);
          return node;
        }, McOpacityClassification::Transparent },
      { "open_pbr_surface", "opaque opacity with transmission", [](mx::DocumentPtr doc) {
          auto node = doc->addNode("open_pbr_surface", "S", mx::SURFACE_SHADER_TYPE_STRING);
          node->setInputValue("geometry_opacity", 1.0f);
          node->setInputValue("transmission_weight", 1.0f);
          return node;
        }, McOpacityClassification::Transparent },

      // Custom graphs
      { "custom", "simple opaque surface", [](mx::DocumentPtr doc) {
          auto node = doc->addNode("surface", "S", mx::SURFACE_SHADER_TYPE_STRING);
          node->setInputValue("opacity", 1.0f);
          return node;
        }, McOpacityClassification::Opaque },
      { "custom", "simple transparent surface", [](mx::DocumentPtr doc) {
          auto node = doc->addNode("surface", "S", mx::SURFACE_SHADER_TYPE_STRING);
          node->setInputValue("opacity", 0.5f);
          return node;
        }, McOpacityClassification::Transparent },
      { "custom", "simple transmissive surface", [](mx::DocumentPtr doc) {
          auto node = doc->addNode("surface", "S", mx::SURFACE_SHADER_TYPE_STRING);
          node->setInputValue("transmission", 1.0f);
          return node;
        }, McOpacityClassification::Transparent },
#if MATERIALX_VERSION >= 13903 // MaterialX fallback behaviour changed
      { "custom", "connected opacity", [](mx::DocumentPtr doc) {
          auto constant = doc->addNode("constant", "C", "float");
          constant->setInputValue("value", 0.5f);
          auto node = doc->addNode("surface", "S", mx::SURFACE_SHADER_TYPE_STRING);
          node->setConnectedNode("opacity", constant);
          return node;
        }, McOpacityClassification::Transparent },
#endif
      { "custom", "opaque mix", [](mx::DocumentPtr doc) {
          auto fg = doc->addNode("surface", "Fg", mx::SURFACE_SHADER_TYPE_STRING);
          auto bg = doc->addNode("surface", "Bg", mx::SURFACE_SHADER_TYPE_STRING);
          auto mix = doc->addNode("mix", "Mix", mx::SURFACE_SHADER_TYPE_STRING);
          mix->setConnectedNode("fg", fg);
          mix->setConnectedNode("bg", bg);
          return mix;
        }, McOpacityClassification::Opaque },
      { "custom", "transparent mix", [](mx::DocumentPtr doc) {
          auto fg = doc->addNode("surface", "Fg", mx::SURFACE_SHADER_TYPE_STRING);
          fg->setInputValue("opacity", 0.5f);
          auto bg = doc->addNode("surface", "Bg", mx::SURFACE_SHADER_TYPE_STRING);
          auto mix = doc->addNode("mix", "Mix", mx::SURFACE_SHADER_TYPE_STRING);
          mix->setConnectedNode("fg", fg);
          mix->setConnectedNode("bg", bg);
          return mix;
        }, McOpacityClassification::Transparent },
    };

    for (const ClassificationCase& testCase : testCases)
    {
      mx::DocumentPtr doc = mx::createDocument();
      mx::NodePtr shader = testCase.createShader(doc);
      REQUIRE(shader);

      McOpacityClassification actual = _ClassifySurfaceShaderOpacity(shader);
      CHECK_MESSAGE(actual == testCase.expected, "opacity classification mismatch: ",
        testCase.baseName, " / ", testCase.testName);
    }
  }

  TEST_CASE("MtlxMdlCodeGen.ExtractImageMetadata")
  {
    mx::DocumentPtr doc = mx::createDocument();

    mx::NodePtr image = doc->addNode("image", "image", "color4");
    image->addInput("file", mx::FILENAME_TYPE_STRING)->setValueString("/textures/albedo.png");

    mx::NodePtr extractR = doc->addNode("extract", "extractR", "float");
    extractR->setConnectedNode("in", image);
    extractR->setInputValue("index", 0);
    mx::NodePtr extractG = doc->addNode("extract", "extractG", "float");
    extractG->setConnectedNode("in", image);
    extractG->setInputValue("index", 1);
    mx::NodePtr extractB = doc->addNode("extract", "extractB", "float");
    extractB->setConnectedNode("in", image);
    extractB->setInputValue("index", 2);

    mx::NodePtr combine = doc->addNode("combine3", "combine", "color3");
    combine->setConnectedNode("in1", extractR);
    combine->setConnectedNode("in2", extractG);
    combine->setConnectedNode("in3", extractB);

    mx::NodePtr surface = doc->addNode("surface", "surface", "surfaceshader");
    surface->setConnectedNode("base_color", combine);

    McImageMetadataMap metadata;
    _ExtractImageMetadata(surface, metadata);

    REQUIRE_EQ(metadata.size(), 1);
    const McImageMetadata& entry = metadata.at("/textures/albedo.png");
    CHECK_EQ(entry.usedChannels, 0x7);
  }

  TEST_CASE("MtlxMdlCodeGen.ExtractImageMetadataThroughNormalMap")
  {
    mx::DocumentPtr doc = mx::createDocument();

    mx::NodePtr image = doc->addNode("image", "image", "vector3");
    image->addInput("file", mx::FILENAME_TYPE_STRING)->setValueString("/textures/normal.png");

    mx::NodePtr multiply = doc->addNode("multiply", "multiply", "vector3");
    multiply->setConnectedNode("in1", image);

    mx::NodePtr normalmap = doc->addNode("normalmap", "normalmap", "vector3");
    normalmap->setConnectedNode("in", multiply);

    mx::NodePtr surface = doc->addNode("surface", "surface", "surfaceshader");
    surface->setConnectedNode("base_color", normalmap);

    McImageMetadataMap metadata;
    _ExtractImageMetadata(surface, metadata);

    REQUIRE_EQ(metadata.size(), 1);
    CHECK_EQ(metadata.at("/textures/normal.png").usedChannels, 0x7);
  }

  TEST_CASE("MtlxMdlCodeGen.ExtractImageMetadataSeparate")
  {
    mx::DocumentPtr doc = mx::createDocument();

    mx::NodePtr image = doc->addNode("image", "image", "color4");
    image->addInput("file", mx::FILENAME_TYPE_STRING)->setValueString("/textures/masks.png");

    mx::NodePtr separate = doc->addNode("separate4", "separate", "multioutput");
    separate->addInput("in", "color4")->setConnectedNode(image);

    mx::NodePtr surface = doc->addNode("surface", "surface", "surfaceshader");
    mx::InputPtr maskInput = surface->addInput("base", "float");
    maskInput->setNodeName(separate->getName());
    maskInput->setOutputString("outg");

    McImageMetadataMap metadata;
    _ExtractImageMetadata(surface, metadata);

    REQUIRE_EQ(metadata.size(), 1);
    CHECK_EQ(metadata.at("/textures/masks.png").usedChannels, 0x2);
  }

  TEST_CASE("MtlxMdlCodeGen.ExtractImageMetadataMergesSharedFiles")
  {
    mx::DocumentPtr doc = mx::createDocument();

    mx::NodePtr image = doc->addNode("image", "image", "color4");
    image->addInput("file", mx::FILENAME_TYPE_STRING)->setValueString("/textures/shared.png");

    mx::NodePtr extractR = doc->addNode("extract", "extractR", "float");
    extractR->setConnectedNode("in", image);
    extractR->setInputValue("index", 0);
    mx::NodePtr extractB = doc->addNode("extract", "extractB", "float");
    extractB->setConnectedNode("in", image);
    extractB->setInputValue("index", 2);

    mx::NodePtr surface = doc->addNode("surface", "surface", "surfaceshader");
    surface->setConnectedNode("base", extractR);
    surface->setConnectedNode("specular", extractB);

    McImageMetadataMap metadata;
    _ExtractImageMetadata(surface, metadata);

    REQUIRE_EQ(metadata.size(), 1);
    CHECK_EQ(metadata.at("/textures/shared.png").usedChannels, 0x5);
  }

  TEST_CASE("MtlxMdlCodeGen.HasDocumentTimeNode")
  {
    {
      mx::DocumentPtr doc = mx::createDocument();
      CHECK_FALSE(_HasDocumentTimeNode(doc));
    }
    {
      mx::DocumentPtr doc = mx::createDocument();
      doc->addNodeGraph("NG")->addNode("constant", "C", "float");
      CHECK_FALSE(_HasDocumentTimeNode(doc));
    }
    {
      mx::DocumentPtr doc = mx::createDocument();
      doc->addNodeGraph("NG")->addNode("time", "T", "float");
      CHECK(_HasDocumentTimeNode(doc));
    }
  }
}
#endif
