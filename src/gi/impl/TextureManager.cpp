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

#include "TextureManager.h"
#include "Gi.h"

#include <gtl/mc/Backend.h>
#include <gtl/gb/Log.h>
#include <gtl/gb/ThreadPool.h>
#include <gtl/ggpu/DeleteQueue.h>
#include <gtl/ggpu/Stager.h>
#include <gtl/imgio/Imgio.h>

#include <xxhash.h>
#include <bc7enc.h>

#include <assert.h>
#include <string.h>
#include <inttypes.h>
#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <mutex>
#include <unordered_set>

namespace fs = std::filesystem;

namespace
{
  using namespace gtl;

  constexpr static const float BYTES_TO_MIB = 1.0f / (1024.0f * 1024.0f);
  constexpr static const uint32_t BC_BLOCK_SIZE = 4;
  constexpr static const uint32_t BC7_BLOCK_BYTES = 16;

  float _ToMib(uint64_t byteCount)
  {
    return float(byteCount) * BYTES_TO_MIB;
  }

  const char* _ImageFormatName(CgpuImageFormat format)
  {
    switch (format)
    {
    case CgpuImageFormat::R8Unorm: return "R8Unorm";
    case CgpuImageFormat::R8G8Unorm: return "R8G8Unorm";
    case CgpuImageFormat::R8G8B8A8Unorm: return "R8G8B8A8Unorm";
    case CgpuImageFormat::R16G16Sfloat: return "R16G16Sfloat";
    case CgpuImageFormat::R16G16B16A16Sfloat: return "R16G16B16A16Sfloat";
    case CgpuImageFormat::R32Sfloat: return "R32Sfloat";
    case CgpuImageFormat::R32G32B32A32Sfloat: return "R32G32B32A32Sfloat";
    case CgpuImageFormat::Bc1Unorm: return "BC1_UNORM";
    case CgpuImageFormat::Bc1UnormSrgb: return "BC1_UNORM_SRGB";
    case CgpuImageFormat::Bc2Unorm: return "BC2_UNORM";
    case CgpuImageFormat::Bc2UnormSrgb: return "BC2_UNORM_SRGB";
    case CgpuImageFormat::Bc3Unorm: return "BC3_UNORM";
    case CgpuImageFormat::Bc3UnormSrgb: return "BC3_UNORM_SRGB";
    case CgpuImageFormat::Bc4Unorm: return "BC4_UNORM";
    case CgpuImageFormat::Bc4Snorm: return "BC4_SNORM";
    case CgpuImageFormat::Bc5Unorm: return "BC5_UNORM";
    case CgpuImageFormat::Bc5Snorm: return "BC5_SNORM";
    case CgpuImageFormat::Bc7Unorm: return "BC7_UNORM";
    case CgpuImageFormat::Bc7UnormSrgb: return "BC7_UNORM_SRGB";
    default: return "Undefined";
    }
  }

  std::vector<uint8_t> _CompressImageToBc7(const ImgioImage& image, uint32_t paddedWidth, uint32_t paddedHeight)
  {
    uint32_t blockCountX = paddedWidth / BC_BLOCK_SIZE;
    uint32_t blockCountY = paddedHeight / BC_BLOCK_SIZE;
    std::vector<uint8_t> compressedData(size_t(blockCountX) * blockCountY * BC7_BLOCK_BYTES);

    bc7enc_compress_block_params params;
    bc7enc_compress_block_params_init(&params);

    uint32_t channelCount = image.channelCount;

    uint8_t blockPixels[BC_BLOCK_SIZE * BC_BLOCK_SIZE * 4];

    for (uint32_t blockY = 0; blockY < blockCountY; blockY++)
    {
      for (uint32_t blockX = 0; blockX < blockCountX; blockX++)
      {
        for (uint32_t y = 0; y < BC_BLOCK_SIZE; y++)
        {
          uint32_t srcY = std::min(blockY * BC_BLOCK_SIZE + y, image.height - 1);

          for (uint32_t x = 0; x < BC_BLOCK_SIZE; x++)
          {
            uint32_t srcX = std::min(blockX * BC_BLOCK_SIZE + x, image.width - 1);
            const uint8_t* srcPixel = &image.data[(size_t(srcY) * image.width + srcX) * channelCount];
            uint8_t* dstPixel = &blockPixels[(y * BC_BLOCK_SIZE + x) * 4];

            dstPixel[0] = srcPixel[0];
            dstPixel[1] = (channelCount > 1) ? srcPixel[1] : 0;
            dstPixel[2] = (channelCount > 2) ? srcPixel[2] : 0;
            dstPixel[3] = (channelCount > 3) ? srcPixel[3] : 255;
          }
        }

        uint8_t* dstBlock = &compressedData[(size_t(blockY) * blockCountX + blockX) * BC7_BLOCK_BYTES];
        bc7enc_compress_block(dstBlock, blockPixels, &params);
      }
    }

    return compressedData;
  }

  CgpuImageFormat _TranslateImageFormat(ImgioFormat format, uint32_t channelCount)
  {
    switch (format)
    {
    case ImgioFormat::Rgba8Unorm:
      if (channelCount == 1) { return CgpuImageFormat::R8Unorm; }
      if (channelCount == 2) { return CgpuImageFormat::R8G8Unorm; }
      return CgpuImageFormat::R8G8B8A8Unorm;
    case ImgioFormat::Rgba16Float:
      if (channelCount <= 2) { return CgpuImageFormat::R16G16Sfloat; }
      return CgpuImageFormat::R16G16B16A16Sfloat;
    case ImgioFormat::R32Float:
      return CgpuImageFormat::R32Sfloat;
    case ImgioFormat::Bc1Unorm:
      return CgpuImageFormat::Bc1Unorm;
    case ImgioFormat::Bc1UnormSrgb:
      return CgpuImageFormat::Bc1UnormSrgb;
    case ImgioFormat::Bc2Unorm:
      return CgpuImageFormat::Bc2Unorm;
    case ImgioFormat::Bc2UnormSrgb:
      return CgpuImageFormat::Bc2UnormSrgb;
    case ImgioFormat::Bc3Unorm:
      return CgpuImageFormat::Bc3Unorm;
    case ImgioFormat::Bc3UnormSrgb:
      return CgpuImageFormat::Bc3UnormSrgb;
    case ImgioFormat::Bc4Unorm:
      return CgpuImageFormat::Bc4Unorm;
    case ImgioFormat::Bc4Snorm:
      return CgpuImageFormat::Bc4Snorm;
    case ImgioFormat::Bc5Unorm:
      return CgpuImageFormat::Bc5Unorm;
    case ImgioFormat::Bc5Snorm:
      return CgpuImageFormat::Bc5Snorm;
    case ImgioFormat::Bc7Unorm:
      return CgpuImageFormat::Bc7Unorm;
    case ImgioFormat::Bc7UnormSrgb:
      return CgpuImageFormat::Bc7UnormSrgb;
    default:
      return CgpuImageFormat::Undefined;
    }
  }

  bool _IsBlockCompressedFormat(ImgioFormat format)
  {
    switch (format)
    {
    case ImgioFormat::Bc1Unorm:
    case ImgioFormat::Bc1UnormSrgb:
    case ImgioFormat::Bc2Unorm:
    case ImgioFormat::Bc2UnormSrgb:
    case ImgioFormat::Bc3Unorm:
    case ImgioFormat::Bc3UnormSrgb:
    case ImgioFormat::Bc4Unorm:
    case ImgioFormat::Bc4Snorm:
    case ImgioFormat::Bc5Unorm:
    case ImgioFormat::Bc5Snorm:
    case ImgioFormat::Bc7Unorm:
    case ImgioFormat::Bc7UnormSrgb:
      return true;
    default:
      return false;
    }
  }

  CgpuImageFormat _TranslateTextureFormat(McTextureFormat format)
  {
    switch (format)
    {
    case McTextureFormat::Rgba8Unorm: return CgpuImageFormat::R8G8B8A8Unorm;
    case McTextureFormat::R32Sfloat: return CgpuImageFormat::R32Sfloat;
    case McTextureFormat::R32G32B32A32Sfloat: return CgpuImageFormat::R32G32B32A32Sfloat;
    default: return CgpuImageFormat::Undefined;
    }
  }

  // Formats with fewer channels than the GPU format requires are expanded. Missing
  // channels default to zero, except for alpha, which defaults to one.
  void _ExpandImageChannels(const ImgioImage& image, uint32_t channelCount, std::vector<uint8_t>& data)
  {
    uint32_t componentSize = ImgioGetFormatComponentSize(image.format);
    uint32_t srcChannelCount = image.channelCount;
    size_t pixelCount = size_t(image.width) * image.height;

    data.resize(pixelCount * channelCount * componentSize, 0);

    for (size_t i = 0; i < pixelCount; i++)
    {
      const uint8_t* src = &image.data[i * srcChannelCount * componentSize];
      uint8_t* dst = &data[i * channelCount * componentSize];
      memcpy(dst, src, srcChannelCount * componentSize);
    }

    if (channelCount == 4 && srcChannelCount < 4 && componentSize <= 2)
    {
      uint8_t alphaBytes[2] = { 0xFF, 0x00 };
      if (componentSize == 2)
      {
        alphaBytes[0] = 0x00;
        alphaBytes[1] = 0x3C; // half(1.0)
      }

      for (size_t i = 0; i < pixelCount; i++)
      {
        uint8_t* dst = &data[(i * channelCount + 3) * componentSize];
        memcpy(dst, alphaBytes, componentSize);
      }
    }
  }

  float _HalfToFloat(uint16_t value)
  {
    uint32_t sign = uint32_t(value & 0x8000) << 16;
    uint32_t exponent = (value >> 10) & 0x1F;
    uint32_t mantissa = value & 0x3FF;

    uint32_t bits;
    if (exponent == 0)
    {
      if (mantissa == 0)
      {
        bits = sign;
      }
      else
      {
        exponent = 127 - 15 + 1;
        while ((mantissa & 0x400) == 0)
        {
          mantissa <<= 1;
          exponent--;
        }
        mantissa &= 0x3FF;
        bits = sign | (exponent << 23) | (mantissa << 13);
      }
    }
    else if (exponent == 31)
    {
      bits = sign | 0x7F800000u | (mantissa << 13);
    }
    else
    {
      bits = sign | ((exponent + (127 - 15)) << 23) | (mantissa << 13);
    }

    float result;
    memcpy(&result, &bits, sizeof(float));
    return result;
  }

  bool _IsChannelConstant(const ImgioImage& image, uint32_t channel, uint32_t channelBytes, uint32_t bytesPerPixel)
  {
    size_t pixelCount = size_t(image.width) * image.height;

    const uint8_t* pixels = image.data.data();
    const uint8_t* first = pixels + channel * channelBytes;

    for (size_t i = 1; i < pixelCount; i++)
    {
      if (memcmp(first, pixels + i * bytesPerPixel + channel * channelBytes, channelBytes) != 0)
      {
        return false;
      }
    }

    return true;
  }

  // Only trailing constant channels can be dropped without shifting data channels. Constant
  // channels that are followed by data channels ('gaps') are kept. Three channels are only
  // kept for 8-bit sRGB images, which can be BC7-compressed without an alpha channel.
  void _DropTrailingConstantChannels(ImgioImage& image, GiTextureChannelInfo& channelInfo, bool isSrgb)
  {
    channelInfo = GiTextureChannelInfo{};

    uint32_t channelBytes = ImgioGetFormatComponentSize(image.format);
    uint32_t channelCount = image.channelCount;
    uint32_t bytesPerPixel = channelBytes * channelCount;

    if (channelCount <= 1 || bytesPerPixel == 0)
    {
      return;
    }

    size_t pixelCount = size_t(image.width) * image.height;
    if (pixelCount == 0 || image.data.size() < pixelCount * bytesPerPixel)
    {
      return;
    }

    uint32_t keepCount = channelCount;
    while (keepCount > 1 && _IsChannelConstant(image, keepCount - 1, channelBytes, bytesPerPixel))
    {
      keepCount--;
    }

    bool canKeepThreeChannels = isSrgb && image.format == ImgioFormat::Rgba8Unorm;

    if (keepCount == channelCount || (keepCount == 3 && !canKeepThreeChannels))
    {
      return;
    }

    //float savedMib = float((channelCount - keepCount) * channelBytes * pixelCount) * BYTES_TO_MIB;
    //GB_DEBUG("dropped constant channels {}x{} {} -> {} (saved {:.3f} MiB)",
    //         image.width, image.height, channelCount, keepCount, savedMib);

    // Channels >= keepCount are implicitly zero, except for alpha which defaults to one.
    if (channelBytes == 1)
    {
      std::array<uint32_t, 4> fallbacks = { 0, 0, 0, 255 };
      for (uint32_t c = keepCount; c < channelCount; c++)
      {
        fallbacks[c] = image.data[c];
      }
      channelInfo.fallbacks = fallbacks;
    }
    else
    {
      std::array<float, 4> fallbacks = { 0.0f, 0.0f, 0.0f, 1.0f };
      for (uint32_t c = keepCount; c < channelCount; c++)
      {
        uint16_t raw;
        memcpy(&raw, image.data.data() + c * channelBytes, sizeof(uint16_t));
        fallbacks[c] = _HalfToFloat(raw);
      }
      channelInfo.fallbacks = fallbacks;
    }

    size_t compactBytesPerPixel = keepCount * channelBytes;
    std::vector<uint8_t> compactData(pixelCount * compactBytesPerPixel);

    const uint8_t* src = image.data.data();
    uint8_t* dst = compactData.data();
    for (size_t i = 0; i < pixelCount; i++)
    {
      memcpy(dst, src, compactBytesPerPixel);
      src += bytesPerPixel;
      dst += compactBytesPerPixel;
    }

    image.channelCount = keepCount;
    image.size = compactData.size();
    image.data = std::move(compactData);
    channelInfo.channelCount = keepCount;
  }

  bool _ReadImage(const char* filePath, GiAssetReader& assetReader, ImgioImage* img, ImgioLoadFlags flags,
                  bool compactChannels, bool requestedSrgb, GiTextureChannelInfo* channelInfo)
  {
    GiAsset* asset = assetReader.open(filePath);
    if (!asset)
    {
      return false;
    }

    size_t size = assetReader.size(asset);
    void* data = assetReader.data(asset);

    bool loadResult = data && ImgioLoadImage(data, size, img, flags) == ImgioError::None;

    assetReader.close(asset);

    if (loadResult && compactChannels)
    {
      assert(channelInfo);

      uint32_t channelCount = img->channelCount;
      bool isSrgb = requestedSrgb || img->colorSpace == ImgioColorSpace::Srgb;

      _DropTrailingConstantChannels(*img, *channelInfo, isSrgb);

      if (img->channelCount != channelCount)
      {
        GB_DEBUG("dropped constant channels of \"{}\" ({} -> {})", filePath, channelCount, img->channelCount);
      }
    }

    return loadResult;
  }

  ImgioLoadFlags _MakeLoadFlags(bool keepHdr, bool greyscaleChannelToRgb)
  {
    ImgioLoadFlags flags = ImgioLoadFlags::None;
    if (keepHdr)
    {
      flags |= ImgioLoadFlags::KeepHdr;
    }
    if (greyscaleChannelToRgb)
    {
      flags |= ImgioLoadFlags::GreyscaleChannelToRgb;
    }
    return flags;
  }

  ImgioColorSpace _ResolveColorSpace(ImgioColorSpace explicitColorSpace, ImgioColorSpace hint)
  {
    if (explicitColorSpace != ImgioColorSpace::Default)
    {
      return explicitColorSpace;
    }
    return hint;
  }

  void _LogTextureColorSpace(const char* path, ImgioColorSpace colorSpace)
  {
    const char* name;

    switch (colorSpace)
    {
    case ImgioColorSpace::Linear: name = "linear"; break;
    case ImgioColorSpace::Srgb: name = "srgb"; break;
    case ImgioColorSpace::Other: name = "other"; break;
    default: name = "default"; break;
    }

    GB_LOG("  {}: {}", name, path);
  }

  enum class UvTileMode
  {
    None,
    Udim,
    UvTile0,
    UvTile1
  };

  struct UvTileMask
  {
    UvTileMode mode = UvTileMode::None;
    std::string prefix;
    std::string suffix;
  };

  struct UvTileEntry
  {
    int32_t u;
    int32_t v;
    std::string path;
  };

  UvTileMask _SplitUvTileMask(const std::string& filePath)
  {
    struct Marker
    {
      const char* str;
      UvTileMode mode;
    };
    constexpr static Marker MARKERS[] = {
      { "<UDIM>", UvTileMode::Udim },
      { "<UVTILE0>", UvTileMode::UvTile0 },
      { "<UVTILE1>", UvTileMode::UvTile1 },
    };

    for (const Marker& marker : MARKERS)
    {
      size_t pos = filePath.find(marker.str);
      if (pos == std::string::npos)
      {
        continue;
      }

      return UvTileMask {
        .mode = marker.mode,
        .prefix = filePath.substr(0, pos),
        .suffix = filePath.substr(pos + strlen(marker.str))
      };
    }

    return {};
  }

  std::string _ExpandUvTileMask(const UvTileMask& mask, int32_t u, int32_t v)
  {
    std::string tile;

    switch (mask.mode)
    {
    case UvTileMode::Udim: {
      // UDIM expands to the four digit number 1000 + (u + 1) + v * 10
      uint32_t number = 1000 + uint32_t(u + 1) + uint32_t(v * 10);
      tile = std::to_string(number);
      break;
    }
    case UvTileMode::UvTile0:
      tile = "_u" + std::to_string(u) + "_v" + std::to_string(v);
      break;
    case UvTileMode::UvTile1:
      tile = "_u" + std::to_string(u + 1) + "_v" + std::to_string(v + 1);
      break;
    default:
      assert(false);
      break;
    }

    return mask.prefix + tile + mask.suffix;
  }

  bool _ParseInt(const char*& str, const char* end, int32_t& value)
  {
    auto [ptr, ec] = std::from_chars(str, end, value);
    if (ec != std::errc())
    {
      return false;
    }

    str = ptr;
    return true;
  }

  bool _ParseUvTile(const std::string& tile, UvTileMode mode, int32_t& u, int32_t& v)
  {
    if (mode == UvTileMode::Udim)
    {
      // Only 1001-1100 are valid UDIM tile numbers.
      if (tile.size() != 4)
      {
        return false;
      }

      int32_t number;
      auto [ptr, ec] = std::from_chars(tile.data(), tile.data() + tile.size(), number);
      if (ec != std::errc() || ptr != tile.data() + tile.size() || number < 1001 || number > 1100)
      {
        return false;
      }

      u = (number - 1001) % 10;
      v = (number - 1001) / 10;
      return true;
    }

    // UVTILE expands to "_u<u>_v<v>"
    const char* str = tile.data();
    const char* end = str + tile.size();

    if (end - str < 2 || str[0] != '_' || str[1] != 'u')
    {
      return false;
    }
    str += 2;

    int32_t tileU, tileV;
    if (!_ParseInt(str, end, tileU) || end - str < 2 || str[0] != '_' || str[1] != 'v')
    {
      return false;
    }
    str += 2;

    if (!_ParseInt(str, end, tileV) || str != end)
    {
      return false;
    }

    int32_t offset = (mode == UvTileMode::UvTile0) ? 0 : 1;
    if (tileU < INT8_MIN + offset || tileU > INT8_MAX + offset ||
        tileV < INT8_MIN + offset || tileV > INT8_MAX + offset)
    {
      return false;
    }

    u = tileU - offset;
    v = tileV - offset;
    return true;
  }

  bool _EnumerateUvTilesFromDirectory(const UvTileMask& mask, std::vector<UvTileEntry>& tiles)
  {
    fs::path prefixPath(mask.prefix);
    fs::path dir = prefixPath.parent_path();
    std::string filePrefix = prefixPath.filename().string();

    // The marker has to be part of the file name.
    if (mask.suffix.find('/') != std::string::npos || mask.suffix.find('\\') != std::string::npos)
    {
      return false;
    }

    if (dir.empty())
    {
      dir = ".";
    }

    std::error_code ec;
    if (!fs::is_directory(dir, ec))
    {
      return false;
    }

    for (const fs::directory_entry& entry : fs::directory_iterator(dir, ec))
    {
      std::string fileName = entry.path().filename().string();

      if (fileName.size() <= filePrefix.size() + mask.suffix.size() ||
          !fileName.starts_with(filePrefix) || !fileName.ends_with(mask.suffix))
      {
        continue;
      }

      std::string tile = fileName.substr(filePrefix.size(), fileName.size() - filePrefix.size() - mask.suffix.size());

      int32_t u, v;
      if (!_ParseUvTile(tile, mask.mode, u, v))
      {
        continue;
      }

      tiles.push_back({ u, v, entry.path().string() });
    }

    return true;
  }

  void _EnumerateUvTilesByProbing(const UvTileMask& mask, GiAssetReader& assetReader,
                                  std::vector<UvTileEntry>& tiles)
  {
    int32_t minTile = (mask.mode == UvTileMode::Udim) ? 0 : -8;
    int32_t maxTile = (mask.mode == UvTileMode::Udim) ? 9 : 15;

    for (int32_t v = minTile; v <= maxTile; v++)
    {
      for (int32_t u = minTile; u <= maxTile; u++)
      {
        std::string path = _ExpandUvTileMask(mask, u, v);
        if (assetReader.exists(path.c_str()))
        {
          tiles.push_back({ u, v, std::move(path) });
        }
      }
    }
  }

  void _EnumerateUvTiles(const UvTileMask& mask, GiAssetReader& assetReader,
                         std::vector<UvTileEntry>& tiles)
  {
    // Packaged paths (e.g. "asset.usdz[texture.<UDIM>.exr]") cannot be enumerated through the
    // file system; resolve the individual tiles through the asset reader instead.
    bool isPackaged = mask.prefix.find('[') != std::string::npos;

    if (!isPackaged && _EnumerateUvTilesFromDirectory(mask, tiles) && !tiles.empty())
    {
      return;
    }

    tiles.clear();
    _EnumerateUvTilesByProbing(mask, assetReader, tiles);
  }
}

namespace gtl
{
  void GiTextureManager::initialize()
  {
    bc7enc_compress_block_init();
  }

  GiTextureManager::ImageUploadInfo GiTextureManager::prepareImageUpload(const ImgioImage& imageData, bool isSrgb)
  {
    ImageUploadInfo uploadInfo;
    uploadInfo.format = _TranslateImageFormat(imageData.format, imageData.channelCount);
    uploadInfo.width = imageData.width;
    uploadInfo.height = imageData.height;
    uploadInfo.size = imageData.size;

    if (_IsBlockCompressedFormat(imageData.format))
    {
      uploadInfo.width = (imageData.width + BC_BLOCK_SIZE - 1) / BC_BLOCK_SIZE * BC_BLOCK_SIZE;
      uploadInfo.height = (imageData.height + BC_BLOCK_SIZE - 1) / BC_BLOCK_SIZE * BC_BLOCK_SIZE;
      return uploadInfo;
    }

    if (imageData.format == ImgioFormat::Rgba8Unorm && isSrgb)
    {
      uint32_t paddedWidth = (imageData.width + BC_BLOCK_SIZE - 1) / BC_BLOCK_SIZE * BC_BLOCK_SIZE;
      uint32_t paddedHeight = (imageData.height + BC_BLOCK_SIZE - 1) / BC_BLOCK_SIZE * BC_BLOCK_SIZE;
      size_t compressedSize = size_t(paddedWidth / BC_BLOCK_SIZE) * (paddedHeight / BC_BLOCK_SIZE) * BC7_BLOCK_BYTES;

      if (compressedSize < imageData.size)
      {
        uploadInfo.preparedData = _CompressImageToBc7(imageData, paddedWidth, paddedHeight);
        uploadInfo.format = CgpuImageFormat::Bc7Unorm;
        uploadInfo.width = paddedWidth;
        uploadInfo.height = paddedHeight;
        uploadInfo.size = uploadInfo.preparedData.size();
        return uploadInfo;
      }
    }

    uint32_t componentSize = ImgioGetFormatComponentSize(imageData.format);
    if (componentSize > 0)
    {
      uint32_t targetChannelCount = cgpuGetImageFormatBpp(uploadInfo.format) / componentSize;

      if (targetChannelCount > imageData.channelCount)
      {
        _ExpandImageChannels(imageData, targetChannelCount, uploadInfo.preparedData);
        uploadInfo.size = uploadInfo.preparedData.size();
      }
    }

    return uploadInfo;
  }

  GiTextureManager::GiTextureManager(CgpuContext* ctx, GiAssetReader& assetReader, GgpuStager& stager,
                                     GgpuDeleteQueue& deleteQueue, GbThreadPool& threadPool)
    : m_ctx(ctx)
    , m_assetReader(assetReader)
    , m_stager(stager)
    , m_deleteQueue(deleteQueue)
    , m_threadPool(threadPool)
  {
    CgpuImageCreateInfo createInfo = {
      .width = 1,
      .height = 1,
      .debugName = "[Fallback texture]"
    };

    CgpuImage image = {};
    uint8_t black[4] = { 0, 0, 0, 255 };
    if (!cgpuCreateImage(m_ctx, createInfo, &image) ||
        !m_stager.stageToImage(black, 4, image, 1, 1, 1))
    {
      GB_ERROR("failed to create fallback image");
      if (image.handle)
      {
        cgpuDestroyImage(m_ctx, image);
      }
      return;
    }

    m_fallbackImage = std::shared_ptr<CgpuImage>(new CgpuImage(image), [deleteQueue = &m_deleteQueue](CgpuImage* d) {
      deleteQueue->pushBack(*d);
      delete d;
    });
  }

  void GiTextureManager::destroy()
  {
    m_fallbackImage.reset();

    for (const auto& pathImagePair : m_fileCache)
    {
      if (GiImagePtr image = pathImagePair.second.image.lock(); image)
      {
        cgpuDestroyImage(m_ctx, *image);
      }
    }
    for (const auto& pathImagePair : m_binaryCache)
    {
      if (GiImagePtr image = pathImagePair.second.lock(); image)
      {
        cgpuDestroyImage(m_ctx, *image);
      }
    }
    m_fileCache.clear();
    m_binaryCache.clear();
  }

  void GiTextureManager::setGreyscaleChannelToRgb(bool enabled)
  {
    if (m_greyscaleChannelToRgb == enabled)
    {
      return;
    }

    m_greyscaleChannelToRgb = enabled;
    m_fileCache.clear(); // we need to reload because channel layout changed
  }

  GiImagePtr GiTextureManager::loadTextureFromFilePath(const char* filePath, bool destroyImmediately, bool keepHdr)
  {
    auto cacheResult = m_fileCache.find(filePath);

    if (cacheResult != m_fileCache.end())
    {
      GiImagePtr image = cacheResult->second.image.lock();

      if (image)
      {
        GB_DEBUG("found image \"{}\" in cache", filePath);
        return image;
      }
    }

    ImgioLoadFlags loadFlags = _MakeLoadFlags(keepHdr, m_greyscaleChannelToRgb);

    ImgioImage imageData;
    if (!_ReadImage(filePath, m_assetReader, &imageData, loadFlags, false, false, nullptr) ||
        imageData.format == ImgioFormat::Unsupported)
    {
      return nullptr;
    }

    GB_LOG("read image \"{}\" ({:.2f} MiB)", filePath, imageData.size * BYTES_TO_MIB);

    bool isSrgb = (imageData.colorSpace == ImgioColorSpace::Srgb);
    ImageUploadInfo uploadInfo = prepareImageUpload(imageData, isSrgb);

    return createImage(filePath, imageData, GiTextureChannelInfo{}, uploadInfo, destroyImmediately);
  }

  GiImagePtr GiTextureManager::createImage(const char* filePath, const ImgioImage& imageData,
                                           const GiTextureChannelInfo& channelInfo, const ImageUploadInfo& uploadInfo,
                                           bool destroyImmediately)
  {
    const uint8_t* imageBytes = uploadInfo.preparedData.empty() ? imageData.data.data() : uploadInfo.preparedData.data();

    CgpuImageCreateInfo createInfo = {
      .width = uploadInfo.width,
      .height = uploadInfo.height,
      .format = uploadInfo.format,
      .debugName = filePath
    };

    GiImagePtr image = makeImagePtr(destroyImmediately);

    bool creationSuccessful = cgpuCreateImage(m_ctx, createInfo, image.get()) &&
                              m_stager.stageToImage(imageBytes, uploadInfo.size, *image, uploadInfo.width, uploadInfo.height, 1, cgpuGetImageFormatBpp(createInfo.format), cgpuGetImageFormatBlockSize(createInfo.format));

    if (!creationSuccessful)
    {
      GB_ERROR("failed to upload image {}", filePath);
      return nullptr;
    }

    if (uploadInfo.format == CgpuImageFormat::Bc7Unorm || uploadInfo.format == CgpuImageFormat::Bc7UnormSrgb)
    {
      GB_DEBUG("compressed image \"{}\" ({:.2f} MiB -> {:.2f} MiB)", filePath, _ToMib(imageData.size), _ToMib(uploadInfo.size));
    }

    m_fileCache[filePath] = {
      .image = std::weak_ptr<CgpuImage>(image),
      .colorSpace = imageData.colorSpace,
      .channelInfo = channelInfo
    };

    return image;
  }

  GiImagePtr GiTextureManager::getFallbackImage()
  {
    return m_fallbackImage;
  }

  GiImagePtr GiTextureManager::makeImagePtr(bool destroyImmediately)
  {
    return std::shared_ptr<CgpuImage>(new CgpuImage, [this, destroyImmediately](CgpuImage* d) {
      if (destroyImmediately)
      {
        cgpuDestroyImage(m_ctx, *d);
      }
      else
      {
        m_deleteQueue.pushBack(*d);
      }
      delete d;
    });
  }

  bool GiTextureManager::loadTextureDescriptions(const std::vector<McTextureDescription>& textureDescriptions,
                                                 std::vector<GiTextureResource>& resources)
  {
    size_t texCount = textureDescriptions.size();

    resources.clear();
    resources.resize(texCount);

    if (texCount == 0)
    {
      return true;
    }

    GB_LOG("loading {} texture resources", texCount);

    struct ResourceLoadInfo
    {
      bool isUvTile = false;
      int32_t uvtileMinU = 0;
      int32_t uvtileMinV = 0;
      uint32_t uvtileWidth = 0;
      uint32_t uvtileHeight = 0;
      std::vector<int32_t> imageRequests; // one entry per image slot; -1 if missing
    };

    struct LoadRequest
    {
      std::string path;
      ImgioImage imageData;
      ImageUploadInfo uploadInfo;
      ImgioColorSpace colorSpace = ImgioColorSpace::Default;
      bool requestedSrgb = false;
      GiTextureChannelInfo channelInfo;
      bool compactChannels = true;
    };

    std::vector<ResourceLoadInfo> loadInfos(texCount);
    std::vector<LoadRequest> loadRequests;
    std::unordered_map<std::string, int32_t> pathToRequest;
    std::vector<uint32_t> loadIndices;
    std::unordered_set<std::string> scheduledPaths;

    auto requestImage = [&](const std::string& path, bool requestedSrgb, bool isUvTile) -> int32_t {
      auto it = pathToRequest.find(path);
      if (it != pathToRequest.end())
      {
        loadRequests[it->second].requestedSrgb |= requestedSrgb;

        if (isUvTile)
        {
          loadRequests[it->second].compactChannels = false;
        }

        return it->second;
      }

      int32_t index = (int32_t) loadRequests.size();
      pathToRequest.emplace(path, index);
      loadRequests.push_back({ .path = path, .requestedSrgb = requestedSrgb, .compactChannels = !isUvTile });

      auto cacheResult = m_fileCache.find(path);
      if (cacheResult != m_fileCache.end() && cacheResult->second.image.lock())
      {
        GiImagePtr image = cacheResult->second.image.lock();
        if (image)
        {
          GB_DEBUG("found image \"{}\" in cache", path);
          loadRequests[index].channelInfo = cacheResult->second.channelInfo;
          return index;
        }
      }

      if (scheduledPaths.insert(path).second)
      {
        loadIndices.push_back((uint32_t) index);
      }
      return index;
    };

    // Collect images to load and resolve uv-tile layouts.
    for (size_t i = 0; i < texCount; i++)
    {
      const McTextureDescription& textureDescription = textureDescriptions[i];
      bool requestedSrgb = textureDescription.colorSpace == ImgioColorSpace::Srgb;

      if (textureDescription.filePath.empty())
      {
        continue; // binary payload texture
      }

      UvTileMask mask = _SplitUvTileMask(textureDescription.filePath);
      if (mask.mode == UvTileMode::None)
      {
        loadInfos[i].imageRequests.push_back(requestImage(textureDescription.filePath, requestedSrgb, false));
        continue;
      }

      std::vector<UvTileEntry> tiles;
      _EnumerateUvTiles(mask, m_assetReader, tiles);

      if (tiles.empty())
      {
        GB_WARN("no uv-tiles found for image \"{}\"", textureDescription.filePath);
        continue;
      }

      int32_t minU = INT32_MAX, maxU = INT32_MIN;
      int32_t minV = INT32_MAX, maxV = INT32_MIN;
      for (const UvTileEntry& tile : tiles)
      {
        minU = std::min(minU, tile.u);
        maxU = std::max(maxU, tile.u);
        minV = std::min(minV, tile.v);
        maxV = std::max(maxV, tile.v);
      }

      ResourceLoadInfo& info = loadInfos[i];
      info.isUvTile = true;
      info.uvtileMinU = minU;
      info.uvtileMinV = minV;
      info.uvtileWidth = uint32_t(maxU - minU + 1);
      info.uvtileHeight = uint32_t(maxV - minV + 1);

      // Guard against pathological tile layouts (UVTILE0/UVTILE1 indices are unbounded).
      constexpr static const uint32_t MAX_UVTILE_COUNT = 4096;
      if (uint64_t(info.uvtileWidth) * info.uvtileHeight > MAX_UVTILE_COUNT)
      {
        GB_ERROR("uv-tile set \"{}\" exceeds the maximum tile count", textureDescription.filePath);
        info = {};
        continue;
      }

      info.imageRequests.assign(size_t(info.uvtileWidth) * info.uvtileHeight, -1);

      for (const UvTileEntry& tile : tiles)
      {
        uint32_t x = uint32_t(tile.u - minU);
        uint32_t y = uint32_t(tile.v - minV);
        info.imageRequests[size_t(y) * info.uvtileWidth + x] = requestImage(tile.path, requestedSrgb, true);
      }
    }

    // Load images in parallel.
    const ImgioLoadFlags loadFlags = _MakeLoadFlags(false, m_greyscaleChannelToRgb);
    std::mutex readyMutex;
    std::condition_variable readyCv;
    std::deque<uint32_t> readyIndices;
    uint32_t pendingLoads = (uint32_t) loadIndices.size();

    constexpr static uint32_t MAX_READY_LOADS = 16; // limit loads to prevent memory exhaustion.

    for (uint32_t i : loadIndices)
    {
      m_threadPool.submit([&, i]() {
        LoadRequest& request = loadRequests[i];

        bool success = _ReadImage(request.path.c_str(), m_assetReader, &request.imageData, loadFlags,
                                  request.compactChannels, request.requestedSrgb, &request.channelInfo) &&
                       request.imageData.format != ImgioFormat::Unsupported;

        if (success)
        {
          GB_LOG("read image \"{}\" ({:.2f} MiB)", request.path, request.imageData.size * BYTES_TO_MIB);

          bool isSrgb = request.requestedSrgb || request.imageData.colorSpace == ImgioColorSpace::Srgb;
          request.uploadInfo = prepareImageUpload(request.imageData, isSrgb);
        }
        else
        {
          request.imageData = {};
        }

        {
          std::unique_lock<std::mutex> lock(readyMutex);
          if (success)
          {
            readyCv.wait(lock, [&]() { return readyIndices.size() < MAX_READY_LOADS; });
            readyIndices.push_back(i);
          }
          pendingLoads--;
        }
        readyCv.notify_all();
      });
    }

    std::vector<GiImagePtr> requestImages(loadRequests.size());

    while (true)
    {
      uint32_t i;

      {
        std::unique_lock<std::mutex> lock(readyMutex);
        readyCv.wait(lock, [&]() { return !readyIndices.empty() || pendingLoads == 0; });

        if (readyIndices.empty())
        {
          break;
        }

        i = readyIndices.front();
        readyIndices.pop_front();
      }

      readyCv.notify_all(); // wake workers waiting for a free ready slot.

      LoadRequest& request = loadRequests[i];
      requestImages[i] = createImage(request.path.c_str(), request.imageData, request.channelInfo, request.uploadInfo, false);
      request.colorSpace = request.imageData.colorSpace;
      request.imageData = {};
      request.uploadInfo = {};
    }

    // Resolve images that were already in the cache.
    for (size_t i = 0; i < loadRequests.size(); i++)
    {
      if (requestImages[i])
      {
        continue;
      }

      auto cacheResult = m_fileCache.find(loadRequests[i].path);
      if (cacheResult != m_fileCache.end())
      {
        requestImages[i] = cacheResult->second.image.lock();

        if (requestImages[i])
        {
          loadRequests[i].colorSpace = cacheResult->second.colorSpace;
        }

        loadRequests[i].channelInfo = cacheResult->second.channelInfo;
      }
    }

    GiImagePtr fallbackImage = getFallbackImage();
    if (!fallbackImage)
    {
      return false;
    }

    for (size_t i = 0; i < texCount; i++)
    {
      const McTextureDescription& textureResource = textureDescriptions[i];
      GiTextureResource& resource = resources[i];
      resource.colorSpace = textureResource.colorSpace;

      if (textureResource.filePath.empty())
      {
        CgpuImageCreateInfo createInfo;
        createInfo.is3d = textureResource.is3dImage;
        createInfo.format = _TranslateTextureFormat(textureResource.format);

        const std::vector<uint8_t>& payload = textureResource.data;
        uint64_t payloadSize = payload.size();
        if (payloadSize == 0)
        {
          GB_ERROR("image {} has no payload", i);
          resource.images.push_back(fallbackImage);
          continue;
        }

        uint64_t hash = XXH64(payload.data(), payloadSize, 0);
        if (auto it = m_binaryCache.find(hash); it != m_binaryCache.end())
        {
          GiImagePtr image = it->second.lock();

          if (image)
          {
            GB_DEBUG("found binary image {:x} in cache", hash);
            resource.images.push_back(image);
            continue;
          }
        }

        GiImagePtr image = makeImagePtr();

        GB_LOG("image {} has binary payload of {:.2f} MiB", i, payloadSize * BYTES_TO_MIB);

        createInfo.width = textureResource.width;
        createInfo.height = textureResource.height;
        createInfo.depth = textureResource.depth;
        createInfo.debugName = "[Payload texture]";

        if (!cgpuCreateImage(m_ctx, createInfo, image.get()) ||
            !m_stager.stageToImage(payload.data(), payloadSize, *image, createInfo.width, createInfo.height, createInfo.depth, cgpuGetImageFormatBpp(createInfo.format)))
        {
          return false;
        }

        m_binaryCache[hash] = std::weak_ptr<CgpuImage>(image);

        resource.images.push_back(image);
        continue;
      }

      const ResourceLoadInfo& info = loadInfos[i];

      if (info.isUvTile)
      {
        resource.uvtileMinU = info.uvtileMinU;
        resource.uvtileMinV = info.uvtileMinV;
        resource.uvtileWidth = info.uvtileWidth;
        resource.uvtileHeight = info.uvtileHeight;

        for (int32_t requestIndex : info.imageRequests)
        {
          if (requestIndex < 0)
          {
            continue;
          }

          ImgioColorSpace hint = loadRequests[requestIndex].colorSpace;
          resource.colorSpace = _ResolveColorSpace(textureResource.colorSpace, hint);

          if (resource.colorSpace != ImgioColorSpace::Default)
          {
            break;
          }
        }

        resource.images.reserve(size_t(info.uvtileWidth) * info.uvtileHeight);

        for (int32_t requestIndex : info.imageRequests)
        {
          GiImagePtr image = (requestIndex >= 0) ? requestImages[requestIndex] : nullptr;

          if (!image)
          {
            image = fallbackImage;
          }

          resource.images.push_back(image);
        }
        continue;
      }

      GiImagePtr image;

      if (!info.imageRequests.empty())
      {
        int32_t requestIndex = info.imageRequests[0];
        image = requestImages[requestIndex];
        resource.colorSpace = _ResolveColorSpace(textureResource.colorSpace, loadRequests[requestIndex].colorSpace);

        const GiTextureChannelInfo& channelInfo = loadRequests[requestIndex].channelInfo;
        resource.fallbacks = channelInfo.fallbacks;
        resource.channelCount = channelInfo.channelCount;
      }

      if (!image)
      {
        GB_ERROR("failed to read image {} from path {}", i, textureResource.filePath);
        image = fallbackImage;
      }

      resource.images.push_back(image);
    }

    m_stager.flush();

    GB_LOG("texture color spaces");
    for (size_t i = 0; i < texCount; i++)
    {
      const McTextureDescription& textureDescription = textureDescriptions[i];

      if (textureDescription.filePath.empty())
      {
        continue; // 3d textures have no color space
      }

      _LogTextureColorSpace(textureDescription.filePath.c_str(), resources[i].colorSpace);
    }

    return true;
  }
}

#ifdef GI_TEST_EXECUTABLE
#include <doctest/doctest.h>

namespace
{
  using namespace gtl;

  ImgioImage _MakeTestImage(uint32_t channelCount, std::vector<uint8_t> data,
                            ImgioFormat format = ImgioFormat::Rgba8Unorm)
  {
    ImgioImage image;
    image.format = format;
    image.channelCount = channelCount;
    image.width = (uint32_t) (data.size() / (channelCount * ImgioGetFormatComponentSize(format)));
    image.height = 1;
    image.size = data.size();
    image.data = std::move(data);
    return image;
  }

  std::vector<uint32_t> _UintFallbacks(const GiTextureChannelInfo& channelInfo)
  {
    const auto* fallbacks = std::get_if<std::array<uint32_t, 4>>(&channelInfo.fallbacks);
    REQUIRE(fallbacks);
    return { (*fallbacks)[0], (*fallbacks)[1], (*fallbacks)[2], (*fallbacks)[3] };
  }
}

TEST_CASE("TextureManager.DropConstantAlphaChannelOfSrgbImage")
{
  // RGBA sRGB: constant alpha is dropped because BC7 supports encoding RGB.
  ImgioImage image = _MakeTestImage(4, { 1, 2, 3, 10,  4, 5, 6, 10 });
  GiTextureChannelInfo channelInfo;

  _DropTrailingConstantChannels(image, channelInfo, true);

  CHECK_EQ(image.channelCount, 3u);
  CHECK_EQ(image.data, (std::vector<uint8_t>{ 1, 2, 3, 4, 5, 6 }));
  CHECK_EQ(channelInfo.channelCount, 3u);
  CHECK_EQ(_UintFallbacks(channelInfo), (std::vector<uint32_t>{ 0, 0, 0, 10 }));
}

TEST_CASE("TextureManager.KeepConstantAlphaChannelOfLinearImage")
{
  // RGBA linear: no three-channel GPU format is available, so alpha is kept.
  ImgioImage image = _MakeTestImage(4, { 1, 2, 3, 10,  4, 5, 6, 10 });
  GiTextureChannelInfo channelInfo;

  _DropTrailingConstantChannels(image, channelInfo, false);

  CHECK_EQ(image.channelCount, 4u);
  CHECK_EQ(image.data.size(), 8u);
  CHECK_EQ(channelInfo.channelCount, 4u);
}

TEST_CASE("TextureManager.DropTrailingConstantChannels")
{
  // Both blue and alpha are constant, so only red and green are kept.
  ImgioImage image = _MakeTestImage(4, { 1, 2, 50, 200,  3, 4, 50, 200 });
  GiTextureChannelInfo channelInfo;

  _DropTrailingConstantChannels(image, channelInfo, true);

  CHECK_EQ(image.channelCount, 2u);
  CHECK_EQ(image.data, (std::vector<uint8_t>{ 1, 2, 3, 4 }));
  CHECK_EQ(channelInfo.channelCount, 2u);
  CHECK_EQ(_UintFallbacks(channelInfo), (std::vector<uint32_t>{ 0, 0, 50, 200 }));
}

TEST_CASE("TextureManager.KeepConstantChannelsFollowedByDataChannels")
{
  // Green is constant but followed by data channels, so it is kept.
  ImgioImage image = _MakeTestImage(4, { 1, 70, 3, 10,  4, 70, 6, 11 });
  GiTextureChannelInfo channelInfo;

  _DropTrailingConstantChannels(image, channelInfo, true);

  CHECK_EQ(image.channelCount, 4u);
  CHECK_EQ(image.data.size(), 8u);
  CHECK_EQ(channelInfo.channelCount, 4u);
}

TEST_CASE("TextureManager.DropConstantChannelSuffix")
{
  // Only red contains data; the whole suffix is constant.
  ImgioImage image = _MakeTestImage(4, { 1, 70, 80, 90,  5, 70, 80, 90 });
  GiTextureChannelInfo channelInfo;

  _DropTrailingConstantChannels(image, channelInfo, false);

  CHECK_EQ(image.channelCount, 1u);
  CHECK_EQ(image.data, (std::vector<uint8_t>{ 1, 5 }));
  CHECK_EQ(channelInfo.channelCount, 1u);
  CHECK_EQ(_UintFallbacks(channelInfo), (std::vector<uint32_t>{ 0, 70, 80, 90 }));
}

TEST_CASE("TextureManager.DropConstantChannelOfRgbImage")
{
  ImgioImage image = _MakeTestImage(3, { 1, 2, 50,  3, 4, 50 });
  GiTextureChannelInfo channelInfo;

  _DropTrailingConstantChannels(image, channelInfo, false);

  CHECK_EQ(image.channelCount, 2u);
  CHECK_EQ(image.data, (std::vector<uint8_t>{ 1, 2, 3, 4 }));
  CHECK_EQ(channelInfo.channelCount, 2u);
  CHECK_EQ(_UintFallbacks(channelInfo), (std::vector<uint32_t>{ 0, 0, 50, 255 }));
}

TEST_CASE("TextureManager.DropConstantChannelsOfFloatImage")
{
  // RGBA16F with R=1, G=2, B=0.5, A=1 and constant blue/alpha.
  ImgioImage image = _MakeTestImage(4, {
    0x00, 0x3C, 0x00, 0x40, 0x00, 0x38, 0x00, 0x3C,
    0x00, 0x40, 0x00, 0x3C, 0x00, 0x38, 0x00, 0x3C
  }, ImgioFormat::Rgba16Float);
  GiTextureChannelInfo channelInfo;

  _DropTrailingConstantChannels(image, channelInfo, false);

  CHECK_EQ(image.channelCount, 2u);
  CHECK_EQ(channelInfo.channelCount, 2u);

  const auto* fallbacks = std::get_if<std::array<float, 4>>(&channelInfo.fallbacks);
  REQUIRE(fallbacks);
  CHECK_EQ((*fallbacks)[2], 0.5f);
  CHECK_EQ((*fallbacks)[3], 1.0f);
}

TEST_CASE("TextureManager.KeepSingleChannelImage")
{
  ImgioImage image = _MakeTestImage(1, { 1, 2 });
  GiTextureChannelInfo channelInfo;

  _DropTrailingConstantChannels(image, channelInfo, true);

  CHECK_EQ(image.channelCount, 1u);
  CHECK_EQ(image.data, (std::vector<uint8_t>{ 1, 2 }));
  CHECK_EQ(channelInfo.channelCount, 4u);
}

TEST_CASE("TextureManager.DropConstantChannelsOfFullyConstantImage")
{
  // Every channel is constant, so all but one are dropped. The pixel count is kept.
  ImgioImage image = _MakeTestImage(4, { 10, 20, 30, 40,  10, 20, 30, 40 });
  GiTextureChannelInfo channelInfo;

  _DropTrailingConstantChannels(image, channelInfo, true);

  CHECK_EQ(image.width, 2u);
  CHECK_EQ(image.height, 1u);
  CHECK_EQ(image.channelCount, 1u);
  CHECK_EQ(image.data, (std::vector<uint8_t>{ 10, 10 }));
  CHECK_EQ(channelInfo.channelCount, 1u);
  CHECK_EQ(_UintFallbacks(channelInfo), (std::vector<uint32_t>{ 0, 20, 30, 40 }));
}

TEST_CASE("TextureManager.TranslateCompressedFormats")
{
  CHECK_EQ(_TranslateImageFormat(ImgioFormat::Bc1Unorm, 4), CgpuImageFormat::Bc1Unorm);
  CHECK_EQ(_TranslateImageFormat(ImgioFormat::Bc1UnormSrgb, 4), CgpuImageFormat::Bc1UnormSrgb);
  CHECK_EQ(_TranslateImageFormat(ImgioFormat::Bc2Unorm, 4), CgpuImageFormat::Bc2Unorm);
  CHECK_EQ(_TranslateImageFormat(ImgioFormat::Bc2UnormSrgb, 4), CgpuImageFormat::Bc2UnormSrgb);
  CHECK_EQ(_TranslateImageFormat(ImgioFormat::Bc3Unorm, 4), CgpuImageFormat::Bc3Unorm);
  CHECK_EQ(_TranslateImageFormat(ImgioFormat::Bc3UnormSrgb, 4), CgpuImageFormat::Bc3UnormSrgb);
  CHECK_EQ(_TranslateImageFormat(ImgioFormat::Bc4Unorm, 1), CgpuImageFormat::Bc4Unorm);
  CHECK_EQ(_TranslateImageFormat(ImgioFormat::Bc4Snorm, 1), CgpuImageFormat::Bc4Snorm);
  CHECK_EQ(_TranslateImageFormat(ImgioFormat::Bc5Unorm, 2), CgpuImageFormat::Bc5Unorm);
  CHECK_EQ(_TranslateImageFormat(ImgioFormat::Bc5Snorm, 2), CgpuImageFormat::Bc5Snorm);
  CHECK_EQ(_TranslateImageFormat(ImgioFormat::Bc7Unorm, 4), CgpuImageFormat::Bc7Unorm);
  CHECK_EQ(_TranslateImageFormat(ImgioFormat::Bc7UnormSrgb, 4), CgpuImageFormat::Bc7UnormSrgb);
}

TEST_CASE("TextureManager.SkipChannelCompactionOfCompressedImage")
{
  ImgioImage image;
  image.format = ImgioFormat::Bc1Unorm;
  image.width = 8;
  image.height = 4;
  image.channelCount = 4;
  image.size = 16;
  image.data = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
  GiTextureChannelInfo channelInfo;

  _DropTrailingConstantChannels(image, channelInfo, true);

  CHECK_EQ(image.channelCount, 4u);
  CHECK_EQ(image.data.size(), 16u);
  CHECK_EQ(channelInfo.channelCount, 4u);
}
#endif
