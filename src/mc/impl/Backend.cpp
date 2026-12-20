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

#include "Backend.h"

#include <mi/mdl_sdk.h>

#include <cassert>
#include <array>
#include <algorithm>
#include <filesystem>

#include <gtl/gb/SmallVector.h>
#include <gtl/gb/Fmt.h>
#include <gtl/gb/Log.h>

#include "MdlMaterial.h"
#include "MdlLogger.h"
#include "MdlRuntime.h"
#include "Runtime.h"

namespace fs = std::filesystem;

namespace gtl
{
  const static char* MDL_OPTION_ERROR = "error setting option";

  std::string _CanonicalizeTexturePath(std::string path)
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

  const static std::array<const char*, size_t(McDf::COUNT)> DF_NAMES = {
    "surface.scattering",
    "surface.emission.emission",
    "surface.emission.intensity",
    "thin_walled",
    "volume.absorption_coefficient",
    "volume.scattering_coefficient",
    "geometry.cutout_opacity",
    "ior",
    "backface.scattering",
    "backface.emission.emission",
    "backface.emission.intensity"
  };

  class McBackend::_Impl
  {
  public:
    _Impl(McMdlRuntime& runtime, mi::base::Handle<mi::neuraylib::IMdl_backend_api> backendApi)
    {
      m_backendApi = backendApi;

      m_logger = mi::base::Handle<McMdlLogger>(runtime.getLogger());
      m_database = mi::base::Handle<mi::neuraylib::IDatabase>(runtime.getDatabase());
      m_transaction = mi::base::Handle<mi::neuraylib::ITransaction>(runtime.getTransaction());
      m_factory = mi::base::Handle<mi::neuraylib::IMdl_factory>(runtime.getFactory());
    }

    bool generateGlslWithDfs(mi::base::Handle<mi::neuraylib::ICompiled_material> compiledMaterial,
                             std::vector<mi::neuraylib::Target_function_description>& genFunctions,
                             std::string& glslSrc,
                             std::vector<McTextureDescription>& textureDescriptions,
                             const McImageMetadataMap& imageMetadataByPath,
                             std::vector<McImageMetadata>& imageMetadata,
                             std::vector<std::string>& stringConstants,
                             bool needsAuxOutput)
    {
      // Backends are not thread-safe, so create one per generation. Creation is not expensive.
      mi::base::Handle<mi::neuraylib::IMdl_backend> backend(m_backendApi->get_backend(mi::neuraylib::IMdl_backend_api::MB_GLSL));

      if (!backend.is_valid_interface())
      {
        m_logger->message(mi::base::MESSAGE_SEVERITY_ERROR, "GLSL backend not supported by MDL runtime");
        return false;
      }

      GB_EXPECT(!backend->set_option("enable_exceptions", "off"), MDL_OPTION_ERROR);
      GB_EXPECT(!backend->set_option("use_renderer_adapt_normal", "on"), MDL_OPTION_ERROR);
      GB_EXPECT(!backend->set_option("enable_auxiliary", needsAuxOutput ? "on" : "off"), MDL_OPTION_ERROR);
      // Pre-normal evaluation results (displacement, cutout opacity) need at least one slot.
      GB_EXPECT(!backend->set_option("num_texture_results", "1"), MDL_OPTION_ERROR);

      return _generateGlslWithDfs(*backend, compiledMaterial, genFunctions, glslSrc,
                                  textureDescriptions, imageMetadataByPath, imageMetadata, stringConstants);
    }

  private:
    bool _generateGlslWithDfs(mi::neuraylib::IMdl_backend& backend,
                              mi::base::Handle<mi::neuraylib::ICompiled_material> compiledMaterial,
                              std::vector<mi::neuraylib::Target_function_description>& genFunctions,
                              std::string& glslSrc,
                              std::vector<McTextureDescription>& textureDescriptions,
                              const McImageMetadataMap& imageMetadataByPath,
                              std::vector<McImageMetadata>& imageMetadata,
                              std::vector<std::string>& stringConstants)
    {
      // Create a separate execution context for each thread.
      mi::base::Handle<mi::neuraylib::IMdl_execution_context> context(m_factory->create_execution_context());
      GB_EXPECT(!context->set_option("resolve_resources", false), MDL_OPTION_ERROR);

      mi::base::Handle<mi::neuraylib::ILink_unit> linkUnit(backend.create_link_unit(m_transaction.get(), context.get()));
      m_logger->flushContextMessages(context.get());

      if (!linkUnit)
      {
        return false;
      }

      mi::Sint32 linkResult = linkUnit->add_material(
        compiledMaterial.get(),
        genFunctions.data(),
        genFunctions.size(),
        context.get()
      );
      m_logger->flushContextMessages(context.get());

      if (linkResult)
      {
        return false;
      }

      mi::base::Handle<const mi::neuraylib::ITarget_code> targetCode(backend.translate_link_unit(linkUnit.get(), context.get()));
      m_logger->flushContextMessages(context.get());

      if (!targetCode)
      {
        return false;
      }

      assert(targetCode->get_ro_data_segment_count() == 0);

      extractTextureInfos(targetCode, textureDescriptions);
      extractImageMetadata(imageMetadataByPath, textureDescriptions, imageMetadata);
      extractStringConstants(targetCode, stringConstants);
      glslSrc = targetCode->get_code();

      return true;
    }

    void extractImageMetadata(const McImageMetadataMap& imageMetadataByPath,
                              const std::vector<McTextureDescription>& textureDescriptions,
                              std::vector<McImageMetadata>& imageMetadata)
    {
      imageMetadata.resize(textureDescriptions.size());

      for (size_t i = 0; i < textureDescriptions.size(); i++)
      {
        if (textureDescriptions[i].filePath.empty())
        {
          continue;
        }

        std::string path = _CanonicalizeTexturePath(textureDescriptions[i].filePath);
        auto it = imageMetadataByPath.find(path);
        if (it != imageMetadataByPath.end())
        {
          imageMetadata[i] = it->second;
        }
      }
    }

    void extractStringConstants(mi::base::Handle<const mi::neuraylib::ITarget_code> targetCode,
                                std::vector<std::string>& stringConstants)
    {
      size_t count = targetCode->get_string_constant_count();

      if (count == 0)
      {
        return;
      }

      stringConstants.resize(count - 1); // empty string at loc 0

      for (size_t i = 1; i < count; i++)
      {
        stringConstants[i - 1] = std::string(targetCode->get_string_constant(i));
      }
    }

    void extractTextureInfos(mi::base::Handle<const mi::neuraylib::ITarget_code> targetCode,
                             std::vector<McTextureDescription>& textureDescriptions)
    {
#if MI_NEURAYLIB_API_VERSION < 51
      size_t texCount = targetCode->get_body_texture_count();
#else
      size_t texCount = targetCode->get_texture_count();
#endif
      textureDescriptions.reserve(texCount);

      // We start at 1 because index 0 is the invalid texture. Texture indices generated by the
      // backend refer to positions in this table, so resources must not be compacted.
      for (size_t i = 1; i < texCount; i++)
      {
#if MI_NEURAYLIB_API_VERSION >= 51
        bool isBodyResource = targetCode->get_texture_is_body_resource(i);
#else
        bool isBodyResource = true;
#endif

        // 1x1 black fallback texture
        McTextureDescription textureResource = {
          .binding = uint32_t(i - 1),
          .is3dImage = false,
          .format = McTextureFormat::Rgba8Unorm,
          .width = 1,
          .height = 1,
          .depth = 1,
          .data = std::vector<uint8_t>(4, 0),
          .filePath = ""
        };

        // Resources that are only referenced by material arguments are not needed; keep a
        // placeholder nevertheless so that texture indices in the generated code stay valid.
        if (!isBodyResource)
        {
          textureDescriptions.push_back(textureResource);
          continue;
        }

        switch (targetCode->get_texture_shape(i))
        {
        case mi::neuraylib::ITarget_code::Texture_shape_2d: {
          std::string filePath = extractTargetCodeTextureFilePath(targetCode, i);
          if (filePath.empty())
          {
            m_logger->message(mi::base::MESSAGE_SEVERITY_ERROR, "2d texture has no URL");
            break;
          }
          textureResource.filePath = filePath;
          break;
        }
        case mi::neuraylib::ITarget_code::Texture_shape_bsdf_data: {
          mi::Size width, height, depth;
#if MI_NEURAYLIB_API_VERSION >= 56
          const char* pixelType;
#endif
          const mi::Float32* dataPtr = targetCode->get_texture_df_data(i, width, height, depth
#if MI_NEURAYLIB_API_VERSION >= 56
            , pixelType
#endif
          );
          assert(dataPtr);

          uint64_t texelCount = uint64_t(width) * height * depth;
          McTextureFormat format;
          std::vector<uint8_t> data;

#if MI_NEURAYLIB_API_VERSION >= 56
          if (pixelType && strcmp(pixelType, "Float32<3>") == 0)
          {
            format = McTextureFormat::R32G32B32A32Sfloat;
            data.resize(texelCount * 4 * sizeof(mi::Float32));
            mi::Float32* dst = reinterpret_cast<mi::Float32*>(&data[0]);
            for (uint64_t t = 0; t < texelCount; t++)
            {
              dst[t * 4 + 0] = dataPtr[t * 3 + 0];
              dst[t * 4 + 1] = dataPtr[t * 3 + 1];
              dst[t * 4 + 2] = dataPtr[t * 3 + 2];
              dst[t * 4 + 3] = 1.0f;
            }
          }
          else if (pixelType && strcmp(pixelType, "Float32") == 0)
          {
            format = McTextureFormat::R32Sfloat;
            data.resize(texelCount * sizeof(mi::Float32));
            memcpy(&data[0], dataPtr, data.size());
          }
          else
          {
            std::string errorMsg = GB_FMT("unsupported DF data pixel type '{}'", pixelType ? pixelType : "");
            m_logger->message(mi::base::MESSAGE_SEVERITY_ERROR, errorMsg.c_str());
            break;
          }
#else
          format = McTextureFormat::R32Sfloat;
          data.resize(texelCount * sizeof(mi::Float32));
          memcpy(&data[0], dataPtr, data.size());
#endif

          textureResource.is3dImage = true;
          textureResource.format = format;
          textureResource.width = (uint32_t) width;
          textureResource.height = (uint32_t) height;
          textureResource.depth = (uint32_t) depth;
          textureResource.data = std::move(data);
          break;
        }
        case mi::neuraylib::ITarget_code::Texture_shape_3d:
          m_logger->message(mi::base::MESSAGE_SEVERITY_ERROR, "3d textures not supported");
          break;
        case mi::neuraylib::ITarget_code::Texture_shape_cube:
          m_logger->message(mi::base::MESSAGE_SEVERITY_ERROR, "Cube maps not supported");
          break;
        case mi::neuraylib::ITarget_code::Texture_shape_ptex:
          m_logger->message(mi::base::MESSAGE_SEVERITY_ERROR, "Ptex textures not supported");
          break;
        case mi::neuraylib::ITarget_code::Texture_shape_invalid:
          m_logger->message(mi::base::MESSAGE_SEVERITY_ERROR, "Unknown texture type");
          break;
        default:
          assert(false);
          break;
        }

        textureDescriptions.push_back(textureResource);
      }
    }

    std::string extractTargetCodeTextureFilePath(mi::base::Handle<const mi::neuraylib::ITarget_code> targetCode, size_t i)
    {
      const char* url = targetCode->get_texture_url(i);
      if (!url)
      {
        return "";
      }

      std::string path(url);

      // If the MDL code is not generated but from a file, we need to convert relative to absolute file paths.
      const char* ownerModule = targetCode->get_texture_owner_module(i);
      if (ownerModule && strlen(ownerModule) > 0)
      {
        auto moduleDbName = GB_FMT("mdl{}", ownerModule);

        mi::base::Handle<const mi::neuraylib::IModule> module(m_transaction->access<const mi::neuraylib::IModule>(moduleDbName.c_str()));

        if (module)
        {
          fs::path parentPath = fs::path(module->get_filename()).parent_path();
          path = (parentPath / path).string();
        }
      }

#if _WIN32
      // MDL paths start with '/c/', but we need 'c:/' on Windows.
      bool shouldHaveDriveSpecifier = path.size() > 2 && path[0] == '/' && path[2] == '/';

      if (shouldHaveDriveSpecifier)
      {
        path[0] = path[1];
        path[1] = ':';
      }
#endif

      return path;
    }

  public:
    mi::base::Handle<McMdlLogger> m_logger;
    mi::base::Handle<mi::neuraylib::IMdl_backend_api> m_backendApi;
    mi::base::Handle<mi::neuraylib::IDatabase> m_database;
    mi::base::Handle<mi::neuraylib::ITransaction> m_transaction;
    mi::base::Handle<mi::neuraylib::IMdl_factory> m_factory;
  };

  bool McBackend::init(McRuntime& runtime)
  {
    assert(!m_impl);

    McMdlRuntime& mdlRuntime = runtime.getMdlRuntime();
    mi::base::Handle<mi::neuraylib::IMdl_backend_api> backendApi(mdlRuntime.getBackendApi());
    mi::base::Handle<mi::neuraylib::IMdl_backend> backend(backendApi->get_backend(mi::neuraylib::IMdl_backend_api::MB_GLSL));
    if (!backend.is_valid_interface())
    {
      mi::base::Handle<McMdlLogger> logger(mdlRuntime.getLogger());
      logger->message(mi::base::MESSAGE_SEVERITY_FATAL, "GLSL backend not supported by MDL runtime");
      return false;
    }

    m_impl = std::make_shared<_Impl>(mdlRuntime, backendApi);
    return true;
  }

  bool McBackend::genGlsl(const McMdlMaterial& material, McDfMap dfMap, McGlslGenResult& result, bool needsAuxOutput)
  {
    std::vector<mi::neuraylib::Target_function_description> fDescs;
    fDescs.reserve(size_t(McDf::COUNT));

    for (const auto& kv : dfMap)
    {
      fDescs.push_back(mi::neuraylib::Target_function_description(DF_NAMES[size_t(kv.first)], kv.second));
    }

    return m_impl->generateGlslWithDfs(material.compiledMaterial, fDescs, result.source,
                                       result.textureDescriptions, material.imageMetadataByPath,
                                       result.imageMetadata, result.stringConstants, needsAuxOutput);
  }
}
