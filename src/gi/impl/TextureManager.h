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

#pragma once

#include <array>
#include <unordered_map>
#include <string>
#include <variant>
#include <vector>

#include <gtl/cgpu/Cgpu.h>
#include <gtl/mc/Backend.h>
#include <gtl/mc/Material.h>

namespace gtl
{
  class GgpuDeleteQueue;
  class GgpuStager;
  class GiAssetReader;
  class GbThreadPool;
  struct ImgioImage;

  using GiImagePtr = std::shared_ptr<CgpuImage>;

  constexpr static const std::array<uint8_t, 4> GI_CHANNEL_MAP_IDENTITY = { 0, 1, 2, 3 };

  using GiChannelFallbacks = std::variant<std::array<float, 4>, std::array<uint32_t, 4>>;

  struct GiTextureChannelInfo
  {
    GiChannelFallbacks fallbacks = std::array<float, 4>{ 0.0f, 0.0f, 0.0f, 0.0f };
    std::array<uint8_t, 4> channelMap = GI_CHANNEL_MAP_IDENTITY;
  };

  struct GiTextureResource
  {
    std::vector<GiImagePtr> images;
    int32_t uvtileMinU = 0;
    int32_t uvtileMinV = 0;
    uint32_t uvtileWidth = 0; // 0 if this is not a uv-tile resource
    uint32_t uvtileHeight = 0;
    bool isNormalized = false;
    GiChannelFallbacks fallbacks = std::array<float, 4>{ 0.0f, 0.0f, 0.0f, 0.0f };
    std::array<uint8_t, 4> channelMap = GI_CHANNEL_MAP_IDENTITY;
  };

  class GiTextureManager
  {
  public:
    static void initialize();

    GiTextureManager(CgpuContext* ctx, GiAssetReader& assetReader, gtl::GgpuStager& stager,
                     GgpuDeleteQueue& deleteQueue, GbThreadPool& threadPool);

    void housekeep();

    void destroy();

    void setGreyscaleChannelToRgb(bool enabled);

  public:
    GiImagePtr loadTextureFromFilePath(const char* filePath,
                                       bool destroyImmediately = false,
                                       bool keepHdr = false);

    bool loadTextureDescriptions(const std::vector<gtl::McTextureDescription>& textureDescriptions,
                                 const std::vector<gtl::McImageMetadata>& imageMetadata,
                                 std::vector<GiTextureResource>& resources);

  private:
    struct ImageUploadInfo
    {
      CgpuImageFormat format = CgpuImageFormat::Undefined;
      uint32_t width = 0;
      uint32_t height = 0;
      size_t size = 0;
      std::vector<uint8_t> preparedData;
    };

    struct FileCacheEntry
    {
      std::weak_ptr<CgpuImage> image;
      McImageMetadata imageMetadata;
      GiTextureChannelInfo channelInfo;
      bool isNormalized = false;
      bool compactChannels = true;
    };

    GiImagePtr makeImagePtr(bool destroyImmediately = false);

    GiImagePtr getFallbackImage();

    ImageUploadInfo prepareImageUpload(const ImgioImage& imageData, bool keepHdr, bool isNormalized,
                                       const GiTextureChannelInfo& channelInfo);

    GiImagePtr createImage(const char* filePath, const ImgioImage& imageData,
                           const GiTextureChannelInfo& channelInfo, const ImageUploadInfo& uploadInfo,
                           const McImageMetadata& imageMetadata, bool isNormalized, bool compactChannels,
                           bool destroyImmediately);

  private:
    CgpuContext* m_ctx;
    GiAssetReader& m_assetReader;
    gtl::GgpuStager& m_stager;
    GgpuDeleteQueue& m_deleteQueue;
    GbThreadPool& m_threadPool;
    GiImagePtr m_fallbackImage;
    std::unordered_map<std::string, FileCacheEntry> m_fileCache;
    std::unordered_map<uint64_t, std::weak_ptr<CgpuImage>> m_binaryCache;
    bool m_greyscaleChannelToRgb = true;
  };
}
