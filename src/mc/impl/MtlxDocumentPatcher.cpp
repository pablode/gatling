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

#include "MtlxDocumentPatcher.h"

#include <MaterialXCore/Types.h>
#include <MaterialXFormat/File.h>
#include <MaterialXFormat/Util.h>

#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <assert.h>
#include <ctype.h>

#include <gtl/gb/Fmt.h>
#include <gtl/gb/Log.h>

namespace mx = MaterialX;

const char* TYPE_COLOR3 = "color3";
const char* TYPE_COLOR4 = "color4";
const char* TYPE_VECTOR3 = "vector3";
const char* TYPE_FLOAT = "float";
const char* TYPE_INTEGER = "integer";
const char* TYPE_BOOL = "boolean";

const char* ENVVAR_GEOMCOLOR_PRIMVAR_NAME = "GTL_GEOMCOLOR_PRIMVAR_NAME";

void _SanitizeFilePath(std::string& path)
{
  // The MDL SDK does not take raw OS paths. First, only forward-facing slashes are allowed.
  std::replace(path.begin(), path.end(), '\\', '/');

  // Second, only UNIX-style absolute paths ('/' prefix, no double colon) are valid.
  bool hasDriveSpecifier = path.size() >= 2 && path[1] == ':';

  if (hasDriveSpecifier)
  {
    path[1] = path[0];
    path[0] = '/';
  }
}

void _SanitizeFilePaths(mx::DocumentPtr document)
{
  for (auto treeIt = document->traverseTree(); treeIt != mx::TreeIterator::end(); ++treeIt)
  {
    mx::ElementPtr elem = treeIt.getElement();

    mx::PortElementPtr portElem = elem->asA<mx::PortElement>();
    if (!portElem)
    {
      continue;
    }

    std::string portType = portElem->getType();
    if (portType != mx::FILENAME_TYPE_STRING)
    {
      continue;
    }

    mx::ValuePtr valuePtr = portElem->getValue();
    if (!valuePtr)
    {
      continue;
    }

    std::string path = valuePtr->asA<std::string>();

    _SanitizeFilePath(path);

    portElem->setValue(path, mx::FILENAME_TYPE_STRING);
  }
}

// The next three functions are a reimplementation of MaterialX's GraphElement::flattenSubgraphs
// with the bugfix from MR 3152 applied.
using MxPortElementVec = std::vector<mx::PortElementPtr>;
using MxSubNodeMap = std::unordered_map<mx::NodePtr, mx::NodePtr>;
using MxDownstreamPortMap = std::unordered_map<mx::NodePtr, MxPortElementVec>;

void _UpdateFlattenedNodeInputs(mx::NodeGraphPtr graph, mx::NodePtr processNode, mx::ConstInterfaceElementPtr decl,
                                const MxSubNodeMap& subNodeMap, MxDownstreamPortMap& downstreamPortMap)
{
  mx::DocumentPtr doc = graph->getDocument();

  for (const auto& subNodePair : subNodeMap)
  {
    mx::NodePtr sourceSubNode = subNodePair.first;
    mx::NodePtr destSubNode = subNodePair.second;

    for (mx::PortElementPtr sourcePort : downstreamPortMap[sourceSubNode])
    {
      if (!sourcePort->isA<mx::Input>())
      {
        continue;
      }

      const mx::NodePtr parent = sourcePort->getParent()->asA<mx::Node>();
      if (!parent)
      {
        continue;
      }

      auto it = subNodeMap.find(parent);
      if (it == subNodeMap.end())
      {
        continue;
      }

      const mx::string& sourcePortName = sourcePort->getName();
      const mx::string& destNodeName = destSubNode->getName();

      mx::InputPtr processNodeInput = it->second->getInput(sourcePortName);
      if (!processNodeInput)
      {
        continue;
      }

      processNodeInput->setNodeName(destNodeName);
    }

    for (mx::InputPtr destInput : destSubNode->getInputs())
    {
      if (!destInput->hasInterfaceName())
      {
        continue;
      }

      const mx::string& destInterfaceName = destInput->getInterfaceName();

      mx::InputPtr sourceInput = processNode->getInput(destInterfaceName);
      if (sourceInput)
      {
        destInput->copyContentFrom(sourceInput);

        mx::NodePtr connectedNode = destInput->getConnectedNode();
        if (connectedNode && downstreamPortMap.count(connectedNode) > 0)
        {
          downstreamPortMap[connectedNode] = connectedNode->getDownstreamPorts();
        }

        continue;
      }

      mx::InputPtr declInput = decl ? decl->getActiveInput(destInterfaceName) : nullptr;
      if (declInput && declInput->hasValueString())
      {
        const mx::string& valueStr = declInput->getValueString();
        destInput->setValueString(valueStr);
      }

      if (declInput && declInput->hasDefaultGeomPropString())
      {
        const mx::string& geomPropString = declInput->getDefaultGeomPropString();

        mx::ConstGeomPropDefPtr geomPropDef = doc->getGeomPropDef(geomPropString);
        if (geomPropDef)
        {
          mx::NodePtr geomNode = graph->addGeomNode(geomPropDef, "geomNode");
          destInput->setConnectedNode(geomNode);
        }
      }

      destInput->removeAttribute(mx::ValueElement::INTERFACE_NAME_ATTRIBUTE);
    }
  }
}

void _RedirectSubgraphOutputs(mx::NodeGraphPtr sourceSubGraph, const MxSubNodeMap& subNodeMap,
                              const MxPortElementVec& downstreamPorts)
{
  for (mx::PortElementPtr downstreamPort : downstreamPorts)
  {
    const mx::string& outputStr = downstreamPort->getOutputString();

    mx::OutputPtr subGraphOutput = sourceSubGraph->getOutput(outputStr);
    if (!subGraphOutput)
    {
      std::vector<mx::OutputPtr> outputs = sourceSubGraph->getOutputs();
      if (outputs.empty())
      {
        continue;
      }
      subGraphOutput = outputs.front();
    }

    std::string sourceNodeName = subGraphOutput->getNodeName();
    mx::NodePtr sourceSubNode = sourceSubGraph->getNode(sourceNodeName);

    auto it = sourceSubNode ? subNodeMap.find(sourceSubNode) : subNodeMap.end();
    if (it != subNodeMap.end())
    {
      sourceNodeName = it->second->getName();
    }

    const mx::string& subGraphOutputStr = subGraphOutput->getOutputString();
    downstreamPort->setOutputString(subGraphOutputStr);
    downstreamPort->setNodeName(sourceNodeName);
  }
}

void _FlattenSubgraphs(mx::NodeGraphPtr graph)
{
  std::vector<mx::NodePtr> nodeQueue = graph->getNodes();

  while (!nodeQueue.empty())
  {
    std::vector<mx::NodePtr> processNodeVec;
    std::unordered_map<mx::NodePtr, mx::NodeGraphPtr> graphImplMap;
    std::unordered_map<mx::NodePtr, mx::ConstInterfaceElementPtr> declarationMap;
    MxDownstreamPortMap downstreamPortMap;

    for (mx::NodePtr node : nodeQueue)
    {
      mx::InterfaceElementPtr impl = node->getImplementation();
      mx::NodeGraphPtr subGraph = impl ? impl->asA<mx::NodeGraph>() : nullptr;
      if (!subGraph)
      {
        continue;
      }

      processNodeVec.push_back(node);
      graphImplMap[node] = subGraph;
      declarationMap[node] = node->getDeclaration();
      downstreamPortMap[node] = node->getDownstreamPorts();

      for (mx::NodePtr sourceSubNode : subGraph->getNodes())
      {
        downstreamPortMap[sourceSubNode] = sourceSubNode->getDownstreamPorts();
      }
    }

    nodeQueue.clear();

    for (mx::NodePtr processNode : processNodeVec)
    {
      mx::NodeGraphPtr sourceSubGraph = graphImplMap[processNode];
      const mx::string& processNodeName = processNode->getName();

      MxSubNodeMap subNodeMap;
      for (mx::NodePtr sourceSubNode : sourceSubGraph->getNodes())
      {
        const mx::string& sourceNodeName = sourceSubNode->getName();
        std::string destName = graph->createValidChildName(sourceNodeName);

        const mx::string& sourceNodeCategory = sourceSubNode->getCategory();
        mx::NodePtr destSubNode = graph->addNode(sourceNodeCategory, destName);

        destSubNode->copyContentFrom(sourceSubNode);

        const mx::string& destNodeName = destSubNode->getName();
        int processNodeChildIndex = graph->getChildIndex(processNodeName);
        graph->setChildIndex(destNodeName, processNodeChildIndex);

        subNodeMap[sourceSubNode] = destSubNode;
        nodeQueue.push_back(destSubNode);
      }

      mx::ConstInterfaceElementPtr decl = declarationMap[processNode];
      _UpdateFlattenedNodeInputs(graph, processNode, decl, subNodeMap, downstreamPortMap);

      const MxPortElementVec& processNodeDownstreamPorts = downstreamPortMap[processNode];
      _RedirectSubgraphOutputs(sourceSubGraph, subNodeMap, processNodeDownstreamPorts);

      graph->removeNode(processNodeName);
    }
  }
}
// End flattening function

mx::PortElementPtr _GetPortInterface(mx::PortElementPtr port)
{
  mx::ElementPtr parent = port->getParent();
  if (!parent)
  {
    return nullptr;
  }

  mx::NodePtr node = parent->asA<mx::Node>();
  if (!node)
  {
    return nullptr;
  }

  mx::NodeDefPtr nodeDef = node->getNodeDef(mx::EMPTY_STRING, true);
  if (!nodeDef)
  {
    return nullptr;
  }

  return nodeDef->getChildOfType<mx::PortElement>(port->getName());
}

mx::string _GetPortType(mx::PortElementPtr port)
{
  mx::PortElementPtr portInterface = _GetPortInterface(port);

  return portInterface ? portInterface->getType() : port->getType();
}

bool _IsVectorOrColorType(const mx::string& type)
{
  return type == "color3" || type == "color4" ||
         type == "vector2" || type == "vector3" || type == "vector4";
}

void _PatchBoolValueMismatches(mx::DocumentPtr document)
{
  for (auto treeIt = document->traverseTree(); treeIt != mx::TreeIterator::end(); ++treeIt)
  {
    mx::ElementPtr elem = treeIt.getElement();

    mx::InputPtr input = elem->asA<mx::Input>();

    if (!input || input->getType() != TYPE_BOOL)
    {
      continue;
    }

    const mx::ValuePtr& value = input->getValue();
    if (!value || !value->isA<int>())
    {
      continue;
    }

    input->setValue(bool(value->asA<int>()));
  }
}

// Houdini's MaterialX-to-USD export writes boolean shader inputs as int attributes,
// because VOP sockets have no boolean type. We fix issues like these using a general
// approach of enforcing NodeDef input value types.
void _PatchIncorrectNodeInputTypes(mx::DocumentPtr document)
{
  for (auto treeIt = document->traverseTree(); treeIt != mx::TreeIterator::end(); ++treeIt)
  {
    mx::ElementPtr elem = treeIt.getElement();

    if (elem->getActiveSourceUri() != document->getSourceUri())
    {
      continue;
    }

    mx::NodePtr node = elem->asA<mx::Node>();
    if (!node)
    {
      continue;
    }

    bool allowRoughMatch = true; // don't reject NodeDef with mismatching input type
    mx::NodeDefPtr nodeDef = node->getNodeDef(mx::EMPTY_STRING, allowRoughMatch);
    if (!nodeDef)
    {
      continue;
    }

    for (mx::InputPtr input : node->getInputs())
    {
      mx::InputPtr declaredInput = nodeDef->getActiveInput(input->getName());
      if (!declaredInput)
      {
        continue;
      }

      const std::string& inputType = input->getType();
      const std::string& declaredType = declaredInput->getType();

      if (inputType == declaredType)
      {
        continue;
      }

      GB_WARN("{}:{} has type {} instead of {}; patching type",
        node->getNamePath(), input->getName(), inputType, declaredType);

      mx::ValuePtr value = input->getValue();
      if (value)
      {
        // re-encode the stored value string
        mx::ValuePtr convertedValue = mx::Value::createValueFromStrings(input->getValueString(), declaredType);

        if (convertedValue)
        {
          input->setValueString(convertedValue->getValueString());
        }
        else if (declaredType == TYPE_BOOL && value->isA<int>())
        {
          input->setValue(value->asA<int>() != 0);
        }
        else if (declaredType == TYPE_INTEGER && value->isA<bool>())
        {
          input->setValue(value->asA<bool>() ? 1 : 0);
        }
        else
        {
          GB_WARN("{}:{} unable to convert {} to new type; removing value",
            node->getNamePath(), input->getName(), input->getValueString());

          input->removeAttribute(mx::ValueElement::VALUE_ATTRIBUTE); // use NodeDef default
        }
      }

      input->setType(declaredType);
    }
  }
}

// Workaround for implicit type conversion issues found in many assets, for example OpenPBR Shader Playground.
// Causes problems with the MDL backend: https://github.com/AcademySoftwareFoundation/MaterialX/issues/1038
void _PatchImplicitTypeConversions(mx::DocumentPtr document)
{
  std::unordered_set<mx::ElementPtr> addedNodes;

  for (auto treeIt = document->traverseTree(); treeIt != mx::TreeIterator::end(); ++treeIt)
  {
    mx::ElementPtr elem = treeIt.getElement();

    if (!elem || elem->getActiveSourceUri() != document->getSourceUri() || addedNodes.contains(elem->getParent()))
    {
      continue;
    }

    mx::InputPtr input = elem->asA<mx::Input>();
    if (!input)
    {
      continue;
    }

    mx::OutputPtr output = input->getConnectedOutput();
    if (!output)
    {
      continue;
    }

    mx::string inputType = _GetPortType(input);
    mx::string outputType = _GetPortType(output);

    if (inputType == outputType)
    {
      continue;
    }

    std::string conversionND = GB_FMT("ND_convert_{}_{}", outputType, inputType);

    std::string nodeCategory;
    if (document->getNodeDef(conversionND))
    {
      nodeCategory = "convert";
    }
    else if (inputType == "float" && _IsVectorOrColorType(outputType))
    {
      nodeCategory = "extract";
    }
    else
    {
      GB_WARN("invalid connection types between {} ({}) -> {} ({})",
        input->getName(), inputType, output->getName(), outputType);
      continue;
    }

    std::string nodeName = mx::EMPTY_STRING; // auto-assign
    std::string nodeType = inputType;
    mx::NodePtr node = document->addNode(nodeCategory, nodeName, nodeType);

    mx::InputPtr convertInput = node->addInput("in", outputType);
    convertInput->setConnectedOutput(output);

    // Can't clear because we need to preserve other attributes like 'colorspace'.
    input->removeAttribute(mx::PortElement::OUTPUT_ATTRIBUTE);
    input->removeAttribute(mx::PortElement::NODE_GRAPH_ATTRIBUTE);
    input->setType(nodeType);
    input->setConnectedNode(node);

    addedNodes.insert(node);

    GB_DEBUG("patched invalid connection types between {} ({}) -> {} ({})",
      input->getName(), inputType, output->getName(), outputType);
  }
}

// This function serves two purposes: first, for USD versions below 23.11, we
// translate the 'sourceColorSpace' input to actual MaterialX colorspaces (this
// input is not part of the NodeDef, but we add it in the render delegate and
// HdMtlx permissively forwards it).
//
// The second purpose is to overwrite the 'auto' colorspace (which is the default
// if none other has been explicitly set) with an appropriate colorspace based on
// the image's usage.
void _PatchUsdUVTextureColorSpaces(mx::DocumentPtr document)
{
  for (auto treeIt = document->traverseTree(); treeIt != mx::TreeIterator::end(); ++treeIt)
  {
    mx::ElementPtr elem = treeIt.getElement();

    mx::InputPtr textureInput = elem->asA<mx::Input>();
    if (!textureInput || textureInput->hasColorSpace())
    {
      continue;
    }

    mx::ElementPtr upstreamElem = textureInput->getParent();
    mx::NodePtr downstreamNode = textureInput->getConnectedNode();
    if (!upstreamElem || !downstreamNode || downstreamNode->hasColorSpace())
    {
      continue;
    }

    mx::NodePtr upstreamNode = upstreamElem->asA<mx::Node>();
    if (!upstreamNode)
    {
      continue;
    }

    const mx::string& downstreamCategory = downstreamNode->getCategory();
    if (downstreamCategory != "UsdUVTexture")
    {
      continue;
    }

    mx::InputPtr colorSpaceInput = downstreamNode->getActiveInput("sourceColorSpace");
    mx::string textureInputName = textureInput->getName();

    std::string colorSpaceString = colorSpaceInput ? colorSpaceInput->getValueString() : "auto";

    const mx::string& upstreamCategory = upstreamNode->getCategory();
    bool isUpstreamUsdPreviewSurface = (upstreamCategory == "UsdPreviewSurface");

    bool isUsdPreviewSurfaceSrgbInput = isUpstreamUsdPreviewSurface &&
      (textureInputName == "diffuseColor" || textureInputName == "emissiveColor" || textureInputName == "specularColor");

    // Not spec-conform but should be more correct in most cases.
    bool isSrgbColorSpace = (colorSpaceString == "sRGB") || (colorSpaceString == "auto" && isUsdPreviewSurfaceSrgbInput);

    textureInput->setColorSpace(isSrgbColorSpace ? "srgb_texture" : "lin_rec709");

    // Prevent any other kind of processing.
    if (colorSpaceInput)
    {
      downstreamNode->removeInput(colorSpaceInput->getName());
    }
  }
}

// MDL spec 1.7.2 17th Jan 2022, section 5.6
std::unordered_set<std::string_view> s_reservedMDLIdentifiers = {
  "annotation", "auto", "bool", "bool2", "bool3", "bool4", "break", "bsdf",
  "bsdf_measurement", "case", "cast", "color", "const", "continue", "default",
  "do", "double", "double2", "double2x2", "double2x3", "double3", "double3x2",
  "double3x3", "double3x4", "double4", "double4x3", "double4x4", "double4x2",
  "double2x4", "edf", "else", "enum", "export", "false", "float", "float2",
  "float2x2", "float2x3", "float3", "float3x2", "float3x3", "float3x4",
  "float4", "float4x3", "float4x4", "float4x2", "float2x4", "for", "hair_bsdf",
  "if", "import", "in", "int", "int2", "int3", "int4", "intensity_mode",
  "intensity_power", "intensity_radiant_exitance", "let", "light_profile",
  "material", "material_emission", "material_geometry", "material_surface",
  "material_volume", "mdl", "module", "package", "return", "string", "struct",
  "switch", "texture_2d", "texture_3d", "texture_cube", "texture_ptex", "true",
  "typedef", "uniform", "using", "varying", "vdf", "while", "catch", "char",
  "class", "const_cast", "delete", "dynamic_cast", "explicit", "extern",
  "external", "foreach", "friend", "goto", "graph", "half", "half2", "half2x2",
  "half2x3", "half3", "half3x2", "half3x3", "half3x4", "half4", "half4x3",
  "half4x4", "half4x2", "half2x4", "inline", "inout", "lambda", "long",
  "mutable", "namespace", "native", "new", "operator", "out", "phenomenon",
  "private", "protected", "public", "reinterpret_cast", "sampler", "shader",
  "short", "signed", "sizeof", "static", "static_cast", "technique", "template",
  "this", "throw", "try", "typeid", "typename", "union", "unsigned", "virtual",
  "void", "volatile", "wchar_t"
};

// MDL spec section 5.5 and 5.6: "An identifier is an alphabetic character followed
// by a possibly empty sequence of alphabetic characters, decimal digits, and underscores,
// that is neither a typename nor a reserved word."
// https://raytracing-docs.nvidia.com/mdl/specification/MDL_spec_1.7.2_17Jan2022.pdf
bool _MakeValidMDLIdentifier(std::string& str)
{
  assert(!str.empty());
  bool strChanged = false;

  // Replace all chars that are not 1) alphabetic or 2) decimal or 3) underscores with underscores
  for (size_t i = 0; i < str.size(); i++)
  {
    char c = str[i];

    if (isalnum(c) || c == '_')
    {
      continue;
    }

    str[i] = '_';
    strChanged |= true;
  }

  bool invalidFirstChar = !isalpha(str[0]);
  bool isReservedKeyword = s_reservedMDLIdentifiers.find(str) != s_reservedMDLIdentifiers.end();

  bool usePrefix = invalidFirstChar || isReservedKeyword;
  if (usePrefix)
  {
    str = GB_FMT("gtl__{}", str);
    strChanged |= true;
  }

  return strChanged;
}

void _PatchNodeNames(mx::DocumentPtr document)
{
  for (auto treeIt = document->traverseTree(); treeIt != mx::TreeIterator::end(); ++treeIt)
  {
    mx::ElementPtr elem = treeIt.getElement();

    mx::NodePtr node = elem->asA<mx::Node>();
    if (!node)
    {
      continue;
    }

    std::string newName = node->getName();

    if (!_MakeValidMDLIdentifier(newName))
    {
      continue;
    }

    std::string oldName = node->getName();

    // FIXME: this 'node renaming' algorithm works, but is not likely to cover all cases.
    // Ideally, there should a MaterialX library function for this purpose.
    for (mx::NodeGraphPtr nodeGraph : document->getNodeGraphs())
    {
      for (mx::OutputPtr output : nodeGraph->getOutputs())
      {
        if (output->getConnectedNode() == node)
        {
          output->setNodeName(newName);
        }
      }
    }
    for (mx::OutputPtr output : node->getOutputs())
    {
      if (output->getNodeName() == oldName)
      {
        output->setNodeName(newName);
      }
    }

    mx::ElementPtr parent = node->getParent();
    if (parent)
    {
      for (auto childIt = parent->traverseTree(); childIt != mx::TreeIterator::end(); ++childIt)
      {
        mx::InputPtr input = childIt.getElement()->asA<mx::Input>();

        if (input && input->getNodeName() == oldName)
        {
          input->setNodeName(newName);
        }
      }
    }

    node->setName(newName);
  }
}

void _PatchSecondaryTexcoordIndices(mx::DocumentPtr document)
{
  for (auto treeIt = document->traverseTree(); treeIt != mx::TreeIterator::end(); ++treeIt)
  {
    mx::ElementPtr elem = treeIt.getElement();

    mx::NodePtr node = elem->asA<mx::Node>();
    if (!node || node->getCategory() != "texcoord")
    {
      continue;
    }

    mx::InputPtr indexInput = node->getActiveInput("index");
    if( !indexInput)
    {
      continue;
    }

    mx::ValuePtr boxedIndex = indexInput->getValue();
    if (!boxedIndex || !boxedIndex->isA<int>())
    {
      continue;
    }

    int index = boxedIndex->asA<int>();
    if (index == 0)
    {
      continue;
    }

    node->setNodeDefString(GB_FMT("ND_geompropvalue_{}", node->getType()));
    node->setCategory("geompropvalue");

    for (mx::InputPtr input : node->getInputs())
    {
      node->removeInput(input->getName());
    }

    mx::InputPtr geompropInput = node->addInput("geomprop", mx::STRING_TYPE_STRING);

    std::string primvarName = GB_FMT("st{}", index);
    geompropInput->setValueString(primvarName);

    GB_WARN("texcoord node \"{}\" has unsupported index {}; patching to geompropvalue of \"{}\"",
      node->getNamePath(), index, primvarName);
  }
}

void _PatchGeomColorNodes(mx::DocumentPtr document)
{
  const char* primvarBaseName = getenv(ENVVAR_GEOMCOLOR_PRIMVAR_NAME);
  if (!primvarBaseName)
  {
    primvarBaseName = "displayColor";
  }

  for (auto treeIt = document->traverseTree(); treeIt != mx::TreeIterator::end(); ++treeIt)
  {
    mx::ElementPtr elem = treeIt.getElement();

    mx::NodePtr node = elem->asA<mx::Node>();
    if (!node)
    {
      continue;
    }

    const mx::string& category = node->getCategory();
    if (category != "geomcolor")
    {
      continue;
    }

    const mx::string& nodeType = node->getType();
    if (nodeType != TYPE_COLOR3)
    {
      if (nodeType != TYPE_COLOR4 && nodeType != TYPE_FLOAT)
      {
        // FIXME: we could implement these types via 'displayOpacity' and <separate>
        GB_WARN("unsupported geomcolor type {}", nodeType);
      }
      continue;
    }

    std::string primvarName = primvarBaseName;
    if (auto indexInput = node->getInput("index"); indexInput && indexInput->hasValue())
    {
      mx::ValuePtr value = indexInput->getValue();
      if (value->isA<int>())
      {
        int index = value->asA<int>();
        if (index > 0)
        {
          primvarName = GB_FMT("{}{}", primvarName, index);
        }
      }
    }

    node->setNodeDefString("ND_geompropvalue_color3");
    node->setCategory("geompropvalue");
    for (mx::InputPtr input : node->getInputs())
    {
      node->removeInput(input->getName());
    }

    mx::InputPtr geompropInput = node->addInput("geomprop", mx::STRING_TYPE_STRING);
    geompropInput->setValueString(primvarName);

    GB_WARN("replaced color node \"{}\" with geompropvalue \"{}\"",
      node->getNamePath(), primvarName);
  }
}

void _PatchFrameNodes(mx::DocumentPtr document)
{
  for (auto treeIt = document->traverseTree(); treeIt != mx::TreeIterator::end(); ++treeIt)
  {
    mx::ElementPtr elem = treeIt.getElement();

    mx::NodePtr node = elem->asA<mx::Node>();
    if (!node)
    {
      continue;
    }

    const mx::string& category = node->getCategory();
    if (category != "frame")
    {
      continue;
    }

    node->setNodeDefString("ND_geompropvalue_float");
    node->setCategory("geompropvalue");
    node->setType(TYPE_FLOAT);
    node->addInput("geomprop", mx::STRING_TYPE_STRING)->setValueString("FRAME");

    GB_DEBUG("replaced frame node \"{}\" with geompropvalue", node->getNamePath());
  }
}

void _PatchAdskConverterNodes(mx::DocumentPtr document)
{
  for (auto treeIt = document->traverseTree(); treeIt != mx::TreeIterator::end(); ++treeIt)
  {
    mx::ElementPtr elem = treeIt.getElement();

    mx::NodePtr node = elem->asA<mx::Node>();
    if (!node || node->getCategory() != "adsk_converter")
    {
      continue;
    }

    mx::InputPtr input = node->getInput("in");
    const mx::string& outputType = node->getType();

    std::string newNodeDef;
    if (input && !outputType.empty())
    {
      newNodeDef = GB_FMT("ND_convert_{}_{}", input->getType(), outputType);
    }
    else
    {
      constexpr std::string_view ADSK_NODEDEF_PREFIX = "ND_adsk_converter_";

      const mx::string& nodeDef = node->getNodeDefString();
      if (nodeDef.find(ADSK_NODEDEF_PREFIX) == 0)
      {
        newNodeDef = GB_FMT("ND_convert_{}", nodeDef.substr(ADSK_NODEDEF_PREFIX.length()));
      }
    }

    node->setCategory("convert");
    node->setNodeDefString(newNodeDef);

    GB_DEBUG("replaced adsk converter node {}", node->getNamePath());
  }
}

// We're guaranteed to use st/st0/UV0 as texture coordinates in our vertex data, so prefer
// this to explicitly sampling a primvar for performance reasons.
void _PatchDefaultGeomprops(mx::DocumentPtr document)
{
  for (auto treeIt = document->traverseTree(); treeIt != mx::TreeIterator::end(); ++treeIt)
  {
    mx::ElementPtr elem = treeIt.getElement();

    mx::NodePtr node = elem->asA<mx::Node>();
    if (!node)
    {
      continue;
    }

    const mx::string& category = node->getCategory();

    if (category != "geompropvalue")
    {
      continue;
    }

    mx::InputPtr input = node->getActiveInput("geomprop");
    if( !input)
    {
      continue;
    }

    mx::ValuePtr value = input->getValue();
    if (!value || !value->isA<std::string>())
    {
      continue;
    }

    std::string geomprop = value->asA<std::string>();

    bool isTexcoord = geomprop == "st" ||
                      geomprop == "st0" ||
                      geomprop == "st_0" ||
                      geomprop == "map1" ||
                      geomprop == "UV0" ||
                      geomprop == "UVMap";

    bool isTangent = (geomprop == "tangents");

    if (!isTexcoord && !isTangent)
    {
      continue;
    }

    for (mx::InputPtr i : node->getInputs())
    {
      node->removeInput(i->getName());
    }

    mx::string newCategory = isTexcoord ? "texcoord" : "tangent";
    mx::string newNodeDef = GB_FMT("ND_{}_{}", newCategory, node->getType());

    node->setNodeDefString(newNodeDef);
    node->setCategory(newCategory);

    GB_DEBUG("replaced geompropvalue {}:{} -> {} node", node->getNamePath(), geomprop, newCategory);
  }
}

// OpenUSD uses the "primvar:" prefix for primvar namespacing, but it is not required in
// shading networks. Strip the substring to ensure correct primvar resolution.
void _PatchGeompropPrimvarPrefix(mx::DocumentPtr document)
{
  for (auto treeIt = document->traverseTree(); treeIt != mx::TreeIterator::end(); ++treeIt)
  {
    mx::ElementPtr elem = treeIt.getElement();

    mx::NodePtr node = elem->asA<mx::Node>();
    if (!node)
    {
      continue;
    }

    const mx::string& category = node->getCategory();
    if (category != "geompropvalue")
    {
      continue;
    }

    mx::InputPtr input = node->getActiveInput("geomprop");
    if (!input)
    {
      continue;
    }

    mx::ValuePtr value = input->getValue();
    if (!value || !value->isA<std::string>())
    {
      continue;
    }

    const static std::string PRIMVAR_PREFIX = "primvar:";

    std::string geomprop = value->asA<std::string>();

    if (geomprop.find(PRIMVAR_PREFIX) == 0)
    {
      std::string newGeomprop = geomprop.substr(PRIMVAR_PREFIX.length());
      input->setValue(newGeomprop);

      GB_DEBUG("stripped \"primvar:\" prefix of {}:{}", node->getNamePath(), geomprop);
    }
  }
}

void _RemoveNodeDefAndImpl(mx::DocumentPtr lib, std::string_view name)
{
  for (mx::NodeDefPtr nd : lib->getNodeDefs())
  {
    const std::string& nodeName = nd->getNodeString();

    if (nodeName != name)
    {
      continue;
    }

    GB_DEBUG("removing {}", nodeName);

    lib->removeNodeDef(nd->getName());

    mx::InterfaceElementPtr impl = nd->getImplementation();
    if (!impl || !impl->isA<mx::NodeGraph>())
    {
      continue;
    }

    lib->removeNodeGraph(impl->getName());
  }
}

// Change the default UsdPreviewSurface opacity mode to 'presence'.
void _PatchUsdPreviewSurfaceOpacityModeDefault(const mx::DocumentPtr& document)
{
  constexpr int OPACITY_MODE_PRESENCE = 1; // 'transparent' is 0

  for (mx::NodeDefPtr nodeDef : document->getNodeDefs())
  {
    if (nodeDef->getNodeString() != "UsdPreviewSurface")
    {
      continue;
    }

    mx::InputPtr opacityModeInput = nodeDef->getActiveInput("opacityMode");
    if (!opacityModeInput)
    {
      continue;
    }

    opacityModeInput->setValue(OPACITY_MODE_PRESENCE, TYPE_INTEGER);
  }
}

#ifdef OCIO
void _PatchNonACESColorSpaces(mx::DocumentPtr document, ocio::ConstConfigRcPtr ocioConfig)
{
  // https://github.com/AcademySoftwareFoundation/MaterialX/blob/main/documents/Specification/MaterialX.Specification.md#color-spaces-and-color-management-systems
  const static std::unordered_set<std::string_view> MTLX_COLOR_SPACES = {
    "srgb_texture", "lin_rec709", "g22_rec709", "g18_rec709", "acescg", "g22_ap1", "g18_ap1",
    "lin_srgb", "adobergb", "lin_adobergb", "srgb_displayp3", "lin_displayp3"
  };

  for (auto treeIt = document->traverseTree(); treeIt != mx::TreeIterator::end(); ++treeIt)
  {
    mx::ElementPtr elem = treeIt.getElement();

    if (!elem || !elem->hasColorSpace() || elem->getActiveSourceUri() != document->getSourceUri())
    {
      continue;
    }

    const std::string& colorSpaceName = elem->getColorSpace();

    const char* acesColorSpaceName = nullptr;
    if (colorSpaceName == "Raw" || colorSpaceName == "raw")
    {
      acesColorSpaceName = "lin_rec709";
    }
    else
    {
      ocio::ConstColorSpaceRcPtr colorSpace = ocioConfig->getColorSpace(colorSpaceName.c_str());

      if (!colorSpace)
      {
        GB_WARN("canonical color space for {} not found", colorSpaceName);
        continue;
      }

      for (size_t i = 0; i < colorSpace->getNumAliases(); i++)
      {
        const char* alias = colorSpace->getAlias(i);

        if (MTLX_COLOR_SPACES.find(alias) == MTLX_COLOR_SPACES.end())
        {
          continue;
        }

        acesColorSpaceName = alias;

        if (alias == colorSpaceName)
        {
          break;
        }
      }
    }

    if (!acesColorSpaceName || strcmp(acesColorSpaceName, "") == 0)
    {
      GB_WARN("canonical color space for {} not found", colorSpaceName);
      continue;
    }

    if (acesColorSpaceName == colorSpaceName)
    {
      continue;
    }

    GB_DEBUG("patched color space {} to {}", colorSpaceName, acesColorSpaceName);
    elem->setColorSpace(acesColorSpaceName);
  }
}
#endif

void _RemovePatchedNodeDefs(mx::DocumentPtr document)
{
#if MATERIALX_VERSION < 13904
  _RemoveNodeDefAndImpl(document, "open_pbr_surface");
#endif
#if MATERIALX_VERSION < 13905
  _RemoveNodeDefAndImpl(document, "UsdPreviewSurface");
#endif
}

void _PatchDocumentWithCustomNodes(mx::DocumentPtr document, const std::string& customNodesPath)
{
  const mx::FilePath customNodesDir{customNodesPath};

  mx::FileSearchPath searchPath;
  searchPath.append(customNodesDir);

  mx::DocumentPtr customNodes = mx::createDocument();
  [[maybe_unused]] auto loadCustomNodeFile = [&](const char* fileName)
  {
    mx::FilePath filePath = customNodesDir / fileName;
    if (!filePath.exists())
    {
      GB_ERROR("custom MaterialX library file {} missing", filePath.asString());
      return;
    }
    mx::loadLibrary(filePath, customNodes, searchPath);
  };

#if MATERIALX_VERSION >= 13900 && MATERIALX_VERSION < 13904
  // Workaround for incorrect rendering due to MDL codegen limitation, fixed by MaterialX PRs 2539, 2759
  loadCustomNodeFile("open_pbr_surface.mtlx");
#elif MATERIALX_VERSION == 13810
  // Detect MaterialX 1.38.10-OpenPBR version so we can add a fallback impl if vanilla version is used
  if (document->getNodeGraph("NG_mx39_open_pbr_surface_surfaceshader") != nullptr)
  {
    loadCustomNodeFile("open_pbr_surface_1_38.mtlx");
  }
#endif
#if MATERIALX_VERSION < 13905
  // Backwards compatible implementation with 'opacityMode' input
  loadCustomNodeFile("usd_preview_surface.mtlx");
#endif

  _RemovePatchedNodeDefs(document);
  document->importLibrary(customNodes);
}

namespace gtl
{
  McMtlxDocumentPatcher::McMtlxDocumentPatcher(const mx::DocumentPtr mtlxStdLib,
                                               const std::string& customNodesPath)
  {
    m_stdlib = mtlxStdLib->copy();

    _PatchDocumentWithCustomNodes(m_stdlib, customNodesPath);

    m_stdlibUpsPresence = m_stdlib->copy();
    _PatchUsdPreviewSurfaceOpacityModeDefault(m_stdlibUpsPresence);

#ifdef OCIO
    m_ocioConfig = ocio::Config::CreateFromBuiltinConfig("cg-config-v1.0.0_aces-v1.3_ocio-v2.1");
    if (!m_ocioConfig)
    {
      GB_ERROR("failed to load OCIO config");
    }
#endif
  }

  mx::DocumentPtr McMtlxDocumentPatcher::patch(const mx::DocumentPtr document, bool usdPreviewSurfacePresenceOverride) const
  {
    mx::DocumentPtr docCopy = document->copy();

    //
    // 1. Import stdlib with patched nodes.
    //
    mx::DocumentPtr stdlib = usdPreviewSurfacePresenceOverride ? m_stdlibUpsPresence : m_stdlib;
#if MATERIALX_VERSION >= 13900
    docCopy->setDataLibrary(stdlib);
#else
    _RemovePatchedNodeDefs(docCopy);
    docCopy->importLibrary(stdlib);
#endif

    //
    // 2. Patch high-level nodes.
    //
    _PatchAdskConverterNodes(docCopy);

    _SanitizeFilePaths(docCopy);

    _PatchIncorrectNodeInputTypes(docCopy);

    _PatchBoolValueMismatches(docCopy);

    _PatchImplicitTypeConversions(docCopy);

    _PatchUsdUVTextureColorSpaces(docCopy);

    _PatchNodeNames(docCopy);

    //
    // 3. Flatten BXDFs & helper nodes so that we can patch nested nodes
    //
    // This is needed for the next series of patching steps. For example, the user might use
    // a `UsdPrimvarReader` node, which internally uses the `geompropvalue` node. Without
    // flattening, we can't modify this nested node, such as it is needed for optimizing the
    // access of texture coordinate values (see _PatchDefaultGeomprops).
    for (mx::NodeGraphPtr graph : docCopy->getNodeGraphs())
    {
      if (graph->getActiveSourceUri() == docCopy->getSourceUri())
      {
        // Multi-output node flattening bug was fixed in MR 3152
#if MATERIALX_VERSION <= 13906
        _FlattenSubgraphs(graph);
#else
        graph->flattenSubgraphs();
#endif
      }
    }

    _PatchSecondaryTexcoordIndices(docCopy);

    _PatchGeomColorNodes(docCopy);
#if MATERIALX_VERSION <= 13904
    _PatchFrameNodes(docCopy);
#endif

    _PatchGeompropPrimvarPrefix(docCopy);

    _PatchDefaultGeomprops(docCopy);

#ifdef OCIO
    if (m_ocioConfig)
    {
      _PatchNonACESColorSpaces(docCopy, m_ocioConfig);
    }
#endif

    return docCopy;
  }
}
