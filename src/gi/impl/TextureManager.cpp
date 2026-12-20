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
#include <gtl/gb/Fmt.h>
#include <gtl/gb/Log.h>
#include <gtl/gb/ThreadPool.h>
#include <gtl/ggpu/DeleteQueue.h>
#include <gtl/ggpu/Stager.h>
#include <gtl/imgio/Imgio.h>

#include <xxhash.h>
#include <bc7enc.h>
#include <rgbcx.h>

#include <assert.h>
#include <string.h>
#include <inttypes.h>
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <mutex>

namespace fs = std::filesystem;

namespace
{
  using namespace gtl;

  constexpr static const float BYTES_TO_MIB = 1.0f / (1024.0f * 1024.0f);
  constexpr static const uint32_t BC_BLOCK_SIZE = 4;
  constexpr static const uint32_t BC4_BLOCK_BYTES = 8;
  constexpr static const uint32_t BC_BLOCK_BYTES = 16;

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
    case CgpuImageFormat::Bc4Unorm: return "BC4_UNORM";
    case CgpuImageFormat::Bc5Unorm: return "BC5_UNORM";
    case CgpuImageFormat::Bc7Unorm: return "BC7_UNORM";
    case CgpuImageFormat::Bc7UnormSrgb: return "BC7_UNORM_SRGB";
    default: return "Undefined";
    }
  }

  void _GatherBlockPixels(const uint8_t* pixels, uint32_t width, uint32_t height,
                          uint32_t blockX, uint32_t blockY, uint8_t* blockPixels)
  {
    for (uint32_t y = 0; y < BC_BLOCK_SIZE; y++)
    {
      uint32_t srcY = std::min(blockY * BC_BLOCK_SIZE + y, height - 1);

      for (uint32_t x = 0; x < BC_BLOCK_SIZE; x++)
      {
        uint32_t srcX = std::min(blockX * BC_BLOCK_SIZE + x, width - 1);
        const uint8_t* srcPixel = &pixels[(size_t(srcY) * width + srcX) * 4];
        memcpy(&blockPixels[(y * BC_BLOCK_SIZE + x) * 4], srcPixel, 4);
      }
    }
  }

  std::vector<uint8_t> _CompressImageToBc4(const uint8_t* pixels, uint32_t width, uint32_t height,
                                           uint32_t paddedWidth, uint32_t paddedHeight)
  {
    uint32_t blockCountX = paddedWidth / BC_BLOCK_SIZE;
    uint32_t blockCountY = paddedHeight / BC_BLOCK_SIZE;
    std::vector<uint8_t> compressedData(size_t(blockCountX) * blockCountY * BC4_BLOCK_BYTES);

    uint8_t blockPixels[BC_BLOCK_SIZE * BC_BLOCK_SIZE * 4];

    for (uint32_t blockY = 0; blockY < blockCountY; blockY++)
    {
      for (uint32_t blockX = 0; blockX < blockCountX; blockX++)
      {
        _GatherBlockPixels(pixels, width, height, blockX, blockY, blockPixels);

        uint8_t* dstBlock = &compressedData[(size_t(blockY) * blockCountX + blockX) * BC4_BLOCK_BYTES];
        rgbcx::encode_bc4(dstBlock, blockPixels, 4);
      }
    }

    return compressedData;
  }

  std::vector<uint8_t> _CompressImageToBc5(const uint8_t* pixels, uint32_t width, uint32_t height,
                                           uint32_t paddedWidth, uint32_t paddedHeight)
  {
    uint32_t blockCountX = paddedWidth / BC_BLOCK_SIZE;
    uint32_t blockCountY = paddedHeight / BC_BLOCK_SIZE;
    std::vector<uint8_t> compressedData(size_t(blockCountX) * blockCountY * BC_BLOCK_BYTES);

    uint8_t blockPixels[BC_BLOCK_SIZE * BC_BLOCK_SIZE * 4];

    for (uint32_t blockY = 0; blockY < blockCountY; blockY++)
    {
      for (uint32_t blockX = 0; blockX < blockCountX; blockX++)
      {
        _GatherBlockPixels(pixels, width, height, blockX, blockY, blockPixels);

        uint8_t* dstBlock = &compressedData[(size_t(blockY) * blockCountX + blockX) * BC_BLOCK_BYTES];
        rgbcx::encode_bc5(dstBlock, blockPixels, 0, 1, 4);
      }
    }

    return compressedData;
  }

  std::vector<uint8_t> _CompressImageToBc7(const uint8_t* pixels, uint32_t width, uint32_t height,
                                           uint32_t paddedWidth, uint32_t paddedHeight)
  {
    uint32_t blockCountX = paddedWidth / BC_BLOCK_SIZE;
    uint32_t blockCountY = paddedHeight / BC_BLOCK_SIZE;
    std::vector<uint8_t> compressedData(size_t(blockCountX) * blockCountY * BC_BLOCK_BYTES);

    bc7enc_compress_block_params params;
    bc7enc_compress_block_params_init(&params);

    uint8_t blockPixels[BC_BLOCK_SIZE * BC_BLOCK_SIZE * 4];

    for (uint32_t blockY = 0; blockY < blockCountY; blockY++)
    {
      for (uint32_t blockX = 0; blockX < blockCountX; blockX++)
      {
        _GatherBlockPixels(pixels, width, height, blockX, blockY, blockPixels);

        uint8_t* dstBlock = &compressedData[(size_t(blockY) * blockCountX + blockX) * BC_BLOCK_BYTES];
        bc7enc_compress_block(dstBlock, blockPixels, &params);
      }
    }

    return compressedData;
  }

  CgpuImageFormat _TranslateImageFormat(ImgioFormat format)
  {
    switch (format)
    {
    case ImgioFormat::R8Unorm:
      return CgpuImageFormat::R8Unorm;
    case ImgioFormat::Rg8Unorm:
      return CgpuImageFormat::R8G8Unorm;
    case ImgioFormat::Rgb8Unorm:
    case ImgioFormat::Rgba8Unorm:
      return CgpuImageFormat::R8G8B8A8Unorm;
    case ImgioFormat::R16Float:
    case ImgioFormat::Rg16Float:
      return CgpuImageFormat::R16G16Sfloat;
    case ImgioFormat::Rgb16Float:
    case ImgioFormat::Rgba16Float:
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

  bool _IsHdrFormat(ImgioFormat format)
  {
    switch (format)
    {
    case ImgioFormat::R16Float:
    case ImgioFormat::Rg16Float:
    case ImgioFormat::Rgb16Float:
    case ImgioFormat::Rgba16Float:
      return true;
    default:
      return false;
    }
  }

  ImgioFormat _HdrToLdrFormat(ImgioFormat format)
  {
    switch (format)
    {
    case ImgioFormat::R16Float:
      return ImgioFormat::R8Unorm;
    case ImgioFormat::Rg16Float:
      return ImgioFormat::Rg8Unorm;
    case ImgioFormat::Rgb16Float:
      return ImgioFormat::Rgb8Unorm;
    case ImgioFormat::Rgba16Float:
      return ImgioFormat::Rgba8Unorm;
    default:
      GB_FATAL("invalid HDR image format");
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

  uint8_t _FloatToByte(float value)
  {
    value = std::min(std::max(0.0f, value), 1.0f);
    return (uint8_t) std::floor(255.0f * value);
  }

  ImgioImage _LowerHdrToLdr(const ImgioImage& image)
  {
    ImgioImage result;
    result.width = image.width;
    result.height = image.height;
    result.format = _HdrToLdrFormat(image.format);

    size_t sampleCount = size_t(image.width) * image.height * ImgioGetFormatChannelCount(image.format);
    result.size = sampleCount;
    result.data.resize(result.size);

    for (size_t i = 0; i < sampleCount; i++)
    {
      uint16_t halfValue;
      memcpy(&halfValue, &image.data[i * sizeof(uint16_t)], sizeof(uint16_t));
      result.data[i] = _FloatToByte(_HalfToFloat(halfValue));
    }

    return result;
  }

  // Formats with fewer channels than the GPU format requires are expanded. Missing
  // channels default to zero, except for alpha, which defaults to one.
  void _ExpandImageChannels(const ImgioImage& image, uint32_t targetChannelCount, bool expandGreyscale,
                            std::vector<uint8_t>& data)
  {
    uint32_t componentSize = ImgioGetFormatComponentSize(image.format);
    uint32_t srcChannelCount = ImgioGetFormatChannelCount(image.format);
    size_t pixelCount = size_t(image.width) * image.height;

    data.resize(pixelCount * targetChannelCount * componentSize, 0);

    uint8_t defaultAlpha[2] = { 0xFF, 0x00 };
    if (componentSize == 2)
    {
      defaultAlpha[0] = 0x00;
      defaultAlpha[1] = 0x3C; // half(1.0)
    }

    for (size_t i = 0; i < pixelCount; i++)
    {
      const uint8_t* src = &image.data[i * srcChannelCount * componentSize];
      uint8_t* dst = &data[i * targetChannelCount * componentSize];

      for (uint32_t c = 0; c < targetChannelCount; c++)
      {
        uint32_t srcChannel = c;
        bool hasSource = (c < srcChannelCount);

        if (expandGreyscale)
        {
          if (c < 3)
          {
            srcChannel = 0;
            hasSource = true;
          }
          else if (srcChannelCount == 2)
          {
            srcChannel = 1;
            hasSource = true;
          }
          else
          {
            hasSource = false;
          }
        }

        if (hasSource)
        {
          memcpy(&dst[c * componentSize], &src[srcChannel * componentSize], componentSize);
        }
        else if (c == 3)
        {
          memcpy(&dst[c * componentSize], defaultAlpha, componentSize);
        }
      }
    }
  }

  // Tangent-space normal maps encode unit vectors in RGB.
  bool _IsLikelyNormalMap(const ImgioImage& image)
  {
    if (image.width == 0 || image.height == 0 || _IsBlockCompressedFormat(image.format))
    {
      return false;
    }

    constexpr static const float UNIT_LENGTH_TOLERANCE = 0.10f;
    constexpr static const float MIN_UNIT_LENGTH_FRACTION = 0.75f;
    constexpr static const float MIN_CHANNEL_MEAN = 0.30f;
    constexpr static const float MAX_CHANNEL_MEAN = 0.70f;
    constexpr static const float MIN_BLUE_MEAN = 0.50f;

    uint32_t componentSize = ImgioGetFormatComponentSize(image.format);
    uint32_t channelCount = ImgioGetFormatChannelCount(image.format);

    if (channelCount < 3 || channelCount > 4 || (componentSize != 1 && componentSize != 2))
    {
      return false;
    }

    size_t pixelCount = size_t(image.width) * image.height;
    size_t pixelSize = size_t(channelCount) * componentSize;

    float sumR = 0.0f;
    float sumG = 0.0f;
    float sumB = 0.0f;
    uint64_t unitLengthCount = 0;
    uint64_t sampleCount = 0;

    const uint8_t* pixels = image.data.data();
    size_t dataSize = image.data.size();

    for (size_t pixelIndex = 0; pixelIndex < pixelCount; pixelIndex++)
    {
      size_t offset = pixelIndex * pixelSize;
      if (offset + pixelSize > dataSize)
      {
        break;
      }

      const uint8_t* pixel = pixels + offset;
      float r, g, b;

      if (componentSize == 1)
      {
        r = float(pixel[0]) * (1.0f / 255.0f);
        g = float(pixel[1]) * (1.0f / 255.0f);
        b = float(pixel[2]) * (1.0f / 255.0f);
      }
      else
      {
        uint16_t rBits, gBits, bBits;
        memcpy(&rBits, pixel + 0, sizeof(uint16_t));
        memcpy(&gBits, pixel + 2, sizeof(uint16_t));
        memcpy(&bBits, pixel + 4, sizeof(uint16_t));
        r = _HalfToFloat(rBits);
        g = _HalfToFloat(gBits);
        b = _HalfToFloat(bBits);
      }

      sumR += r;
      sumG += g;
      sumB += b;

      float x = r * 2.0f - 1.0f;
      float y = g * 2.0f - 1.0f;
      float z = b * 2.0f - 1.0f;
      float length = std::sqrt(x * x + y * y + z * z);

      if (std::fabs(length - 1.0f) < UNIT_LENGTH_TOLERANCE)
      {
        unitLengthCount++;
      }
      sampleCount++;
    }

    if (sampleCount == 0)
    {
      return false;
    }

    float invSampleCount = 1.0f / float(sampleCount);
    float meanR = sumR * invSampleCount;
    float meanG = sumG * invSampleCount;
    float meanB = sumB * invSampleCount;
    float unitLengthFraction = float(unitLengthCount) * invSampleCount;

    if (meanR < MIN_CHANNEL_MEAN || meanR > MAX_CHANNEL_MEAN ||
        meanG < MIN_CHANNEL_MEAN || meanG > MAX_CHANNEL_MEAN ||
        meanB < MIN_BLUE_MEAN)
    {
      return false;
    }

    return unitLengthFraction > MIN_UNIT_LENGTH_FRACTION;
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

  ImgioFormat _CompactImageFormat(ImgioFormat format, uint32_t channelCount)
  {
    switch (format)
    {
    case ImgioFormat::Rgba8Unorm:
      if (channelCount == 3)
      {
        return ImgioFormat::Rgb8Unorm;
      }
      if (channelCount == 2)
      {
        return ImgioFormat::Rg8Unorm;
      }
      return ImgioFormat::R8Unorm;
    case ImgioFormat::Rgb8Unorm:
      if (channelCount == 2)
      {
        return ImgioFormat::Rg8Unorm;
      }
      return ImgioFormat::R8Unorm;
    case ImgioFormat::Rgba16Float:
      if (channelCount == 3)
      {
        return ImgioFormat::Rgb16Float;
      }
      if (channelCount == 2)
      {
        return ImgioFormat::Rg16Float;
      }
      return ImgioFormat::R16Float;
    case ImgioFormat::Rgb16Float:
      if (channelCount == 2)
      {
        return ImgioFormat::Rg16Float;
      }
      return ImgioFormat::R16Float;
    case ImgioFormat::Rg8Unorm:
      return ImgioFormat::R8Unorm;
    case ImgioFormat::Rg16Float:
      return ImgioFormat::R16Float;
    default:
      return format;
    }
  }

  enum class GiChannelUsage
  {
    Constant,
    Data,
    Unused
  };

  std::string _ChannelUsageToString(const std::array<GiChannelUsage, 4>& usage, uint32_t channelCount)
  {
    auto toChar = [](GiChannelUsage usage) -> char {
      switch (usage)
      {
      case GiChannelUsage::Constant:
        return 'C';
      case GiChannelUsage::Data:
        return 'D';
      case GiChannelUsage::Unused:
        return 'U';
      }
      return '?';
    };

    std::string result = GB_FMT("{}{}{}{}",
      toChar(usage[0]),
      toChar(usage[1]),
      toChar(usage[2]),
      toChar(usage[3]));
    result.resize(channelCount);
    return result;
  }

  std::array<GiChannelUsage, 4> _DropConstantChannels(ImgioImage& image, uint8_t usedChannels, GiTextureChannelInfo& channelInfo)
  {
    constexpr static const uint32_t CHANNEL_INVALID = 0xFFu;

    channelInfo = GiTextureChannelInfo{};

    std::array<GiChannelUsage, 4> sourceUsage;
    sourceUsage.fill(GiChannelUsage::Unused);

    uint32_t channelBytes = ImgioGetFormatComponentSize(image.format);
    uint32_t channelCount = ImgioGetFormatChannelCount(image.format);
    uint32_t bytesPerPixel = channelBytes * channelCount;

    if ((channelBytes != 1 && channelBytes != 2) || channelCount < 2 || bytesPerPixel == 0)
    {
      return sourceUsage;
    }

    size_t pixelCount = size_t(image.width) * image.height;
    if (pixelCount == 0 || image.data.size() < pixelCount * bytesPerPixel)
    {
      return sourceUsage;
    }

    uint8_t usedMask = (usedChannels == 0xFF) ? 0x0Fu : (usedChannels & 0x0Fu);

    bool constantChannel[4] = {};
    bool keepChannel[4] = {};
    bool anyDropped = false;
    for (uint32_t c = 0; c < channelCount; c++)
    {
      constantChannel[c] = _IsChannelConstant(image, c, channelBytes, bytesPerPixel);
      bool used = ((usedMask >> c) & 1u) != 0;
      keepChannel[c] = used && !constantChannel[c];
      anyDropped = anyDropped || !keepChannel[c];

      if (constantChannel[c])
      {
        sourceUsage[c] = GiChannelUsage::Constant;
      }
      else if (used)
      {
        sourceUsage[c] = GiChannelUsage::Data;
      }
      else
      {
        sourceUsage[c] = GiChannelUsage::Unused;
      }
    }

    if (!anyDropped)
    {
      return sourceUsage;
    }

    uint32_t keptCount = 0;
    for (uint32_t c = 0; c < channelCount; c++)
    {
      keptCount += keepChannel[c] ? 1 : 0;
    }

    if (keptCount == 0)
    {
      uint32_t fallbackChannel = 0;
      for (uint32_t c = 0; c < channelCount; c++)
      {
        if ((usedMask >> c) & 1u)
        {
          fallbackChannel = c;
          break;
        }
      }

      keepChannel[fallbackChannel] = true;
      keptCount = 1;
    }

    std::array<uint8_t, 4> channelMap = { 0, 1, 2, 3 };
    std::array<uint32_t, 4> uintFallbacks = { 0, 0, 0, 255 };
    std::array<float, 4> floatFallbacks = { 0.0f, 0.0f, 0.0f, 1.0f };

    uint32_t keptIndex = 0;
    for (uint32_t c = 0; c < 4; c++)
    {
      if (c < channelCount && keepChannel[c])
      {
        channelMap[c] = uint8_t(keptIndex++);
        continue;
      }

      channelMap[c] = uint8_t(CHANNEL_INVALID);

      if (c >= channelCount || !constantChannel[c])
      {
        continue;
      }

      if (channelBytes == 1)
      {
        uintFallbacks[c] = image.data[c];
      }
      else
      {
        uint16_t raw;
        memcpy(&raw, image.data.data() + c * channelBytes, sizeof(uint16_t));
        floatFallbacks[c] = _HalfToFloat(raw);
      }
    }

    if (channelBytes == 1)
    {
      channelInfo.fallbacks = uintFallbacks;
    }
    else
    {
      channelInfo.fallbacks = floatFallbacks;
    }

    channelInfo.channelMap = channelMap;

    size_t compactBytesPerPixel = keptCount * channelBytes;
    std::vector<uint8_t> compactData(pixelCount * compactBytesPerPixel);

    const uint8_t* src = image.data.data();
    uint8_t* dst = compactData.data();
    for (size_t i = 0; i < pixelCount; i++)
    {
      for (uint32_t c = 0; c < channelCount; c++)
      {
        if (keepChannel[c])
        {
          memcpy(dst, src + c * channelBytes, channelBytes);
          dst += channelBytes;
        }
      }
      src += bytesPerPixel;
    }

    image.format = _CompactImageFormat(image.format, keptCount);
    image.size = compactData.size();
    image.data = std::move(compactData);

    return sourceUsage;
  }

  void _ApplyGreyscaleChannelMap(const ImgioImage& image, GiTextureChannelInfo& channelInfo)
  {
    if (channelInfo.channelMap != GI_CHANNEL_MAP_IDENTITY)
    {
      return;
    }

    if (image.format == ImgioFormat::R8Unorm)
    {
      channelInfo.channelMap = { 0, 0, 0, 0xFF };
      channelInfo.fallbacks = std::array<uint32_t, 4>{ 0, 0, 0, 255 };
    }
    else if (image.format == ImgioFormat::Rg8Unorm)
    {
      channelInfo.channelMap = { 0, 0, 0, 1 };
      channelInfo.fallbacks = std::array<uint32_t, 4>{ 0, 0, 0, 255 };
    }
  }

  bool _ReadImage(const char* filePath, GiAssetReader& assetReader, ImgioImage* img,
                  bool compactChannels, uint8_t usedChannels, bool greyscaleChannelToRgb,
                  GiTextureChannelInfo* channelInfo)
  {
    GiAsset* asset = assetReader.open(filePath);
    if (!asset)
    {
      return false;
    }

    size_t size = assetReader.size(asset);
    void* data = assetReader.data(asset);

    bool loadResult = data && ImgioLoadImage(data, size, img) == ImgioError::None;

    assetReader.close(asset);

    if (loadResult && !_IsBlockCompressedFormat(img->format))
    {
      if (compactChannels)
      {
        assert(channelInfo);

        uint32_t channelCount = ImgioGetFormatChannelCount(img->format);
        std::array<GiChannelUsage, 4> sourceUsage = _DropConstantChannels(*img, usedChannels, *channelInfo);

        if (channelInfo->channelMap != GI_CHANNEL_MAP_IDENTITY)
        {
          std::array<GiChannelUsage, 4> resultUsage;
          resultUsage.fill(GiChannelUsage::Unused);

          for (uint32_t c = 0; c < 4; c++)
          {
            uint8_t src = channelInfo->channelMap[c];
            if (src != 0xFF)
            {
              resultUsage[src] = sourceUsage[c];
            }
          }

          uint32_t newChannelCount = ImgioGetFormatChannelCount(img->format);
          GB_DEBUG("remapped channels of \"{}\" ({} -> {})", filePath,
            _ChannelUsageToString(sourceUsage, channelCount),
            _ChannelUsageToString(resultUsage, newChannelCount));
        }
      }

      if (greyscaleChannelToRgb && channelInfo)
      {
        _ApplyGreyscaleChannelMap(*img, *channelInfo);
      }
    }

    return loadResult;
  }

  bool _IsImageMetadataCompatible(const McImageMetadata& requested, bool requestedCompactChannels,
                                  const McImageMetadata& cached, bool cachedCompactChannels)
  {
    if (requestedCompactChannels != cachedCompactChannels)
    {
      return false;
    }

    uint8_t requestedMask = (requested.usedChannels == 0xFF) ? 0x0Fu : (requested.usedChannels & 0x0Fu);
    uint8_t cachedMask = (cached.usedChannels == 0xFF) ? 0x0Fu : (cached.usedChannels & 0x0Fu);

    return (requestedMask & ~cachedMask) == 0;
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
    rgbcx::init();
  }

  GiTextureManager::ImageUploadInfo GiTextureManager::prepareImageUpload(const ImgioImage& imageData,
                                                                          bool keepHdr,
                                                                          bool isNormalized,
                                                                          const GiTextureChannelInfo& channelInfo)
  {
    if (_IsBlockCompressedFormat(imageData.format))
    {
      uint32_t bcPaddedWidth = (imageData.width + BC_BLOCK_SIZE - 1) / BC_BLOCK_SIZE * BC_BLOCK_SIZE;
      uint32_t bcPaddedHeight = (imageData.height + BC_BLOCK_SIZE - 1) / BC_BLOCK_SIZE * BC_BLOCK_SIZE;

      ImageUploadInfo uploadInfo;
      uploadInfo.format = _TranslateImageFormat(imageData.format);
      uploadInfo.width = bcPaddedWidth;
      uploadInfo.height = bcPaddedHeight;
      uploadInfo.size = imageData.size;
      return uploadInfo;
    }

    ImgioImage loweredImage;
    const ImgioImage* image = &imageData;

    if (!keepHdr && _IsHdrFormat(imageData.format))
    {
      loweredImage = _LowerHdrToLdr(imageData);
      image = &loweredImage;
    }

    uint32_t componentSize = ImgioGetFormatComponentSize(image->format);
    uint32_t channelCount = ImgioGetFormatChannelCount(image->format);
    bool expandGreyscale = m_greyscaleChannelToRgb &&
                           channelInfo.channelMap == GI_CHANNEL_MAP_IDENTITY &&
                           (image->format == ImgioFormat::R8Unorm ||
                            image->format == ImgioFormat::R16Float ||
                            imageData.format == ImgioFormat::Rg8Unorm);

    ImageUploadInfo uploadInfo;
    uint32_t targetChannelCount;

    if (expandGreyscale)
    {
      uploadInfo.format = (componentSize == 1) ? CgpuImageFormat::R8G8B8A8Unorm
                                               : CgpuImageFormat::R16G16B16A16Sfloat;
      targetChannelCount = 4;
    }
    else
    {
      uploadInfo.format = _TranslateImageFormat(image->format);
      targetChannelCount = cgpuGetImageFormatBpp(uploadInfo.format) / componentSize;
    }

    uploadInfo.width = image->width;
    uploadInfo.height = image->height;
    uploadInfo.size = imageData.size;

    if (image != &imageData || targetChannelCount > channelCount || expandGreyscale)
    {
      _ExpandImageChannels(*image, targetChannelCount, expandGreyscale, uploadInfo.preparedData);
      uploadInfo.size = uploadInfo.preparedData.size();
    }

    if (componentSize != 1)
    {
      return uploadInfo;
    }

    uint32_t bcChannelCount = 4;
    if (uploadInfo.format == CgpuImageFormat::R8Unorm)
    {
      bcChannelCount = 1;
    }
    else if (uploadInfo.format == CgpuImageFormat::R8G8Unorm)
    {
      bcChannelCount = 2;
    }

    CgpuImageFormat compressedFormat;
    uint32_t blockBytes;
    if (isNormalized || bcChannelCount == 2)
    {
      compressedFormat = CgpuImageFormat::Bc5Unorm;
      blockBytes = BC_BLOCK_BYTES;
    }
    else if (bcChannelCount == 1)
    {
      compressedFormat = CgpuImageFormat::Bc4Unorm;
      blockBytes = BC4_BLOCK_BYTES;
    }
    else
    {
      compressedFormat = CgpuImageFormat::Bc7Unorm;
      blockBytes = BC_BLOCK_BYTES;
    }

    uint32_t paddedWidth = (image->width + BC_BLOCK_SIZE - 1) / BC_BLOCK_SIZE * BC_BLOCK_SIZE;
    uint32_t paddedHeight = (image->height + BC_BLOCK_SIZE - 1) / BC_BLOCK_SIZE * BC_BLOCK_SIZE;
    size_t compressedSize = size_t(paddedWidth / BC_BLOCK_SIZE) * (paddedHeight / BC_BLOCK_SIZE) * blockBytes;

    if (compressedSize >= uploadInfo.size)
    {
      return uploadInfo;
    }

    if (uploadInfo.format != CgpuImageFormat::R8G8B8A8Unorm)
    {
      _ExpandImageChannels(*image, 4, false, uploadInfo.preparedData);
    }

    const uint8_t* pixels = uploadInfo.preparedData.empty() ? image->data.data() : uploadInfo.preparedData.data();

    if (compressedFormat == CgpuImageFormat::Bc4Unorm)
    {
      uploadInfo.preparedData = _CompressImageToBc4(pixels, image->width, image->height, paddedWidth, paddedHeight);
    }
    else if (compressedFormat == CgpuImageFormat::Bc5Unorm)
    {
      uploadInfo.preparedData = _CompressImageToBc5(pixels, image->width, image->height, paddedWidth, paddedHeight);
    }
    else
    {
      uploadInfo.preparedData = _CompressImageToBc7(pixels, image->width, image->height, paddedWidth, paddedHeight);
    }

    uploadInfo.format = compressedFormat;
    uploadInfo.width = paddedWidth;
    uploadInfo.height = paddedHeight;
    uploadInfo.size = uploadInfo.preparedData.size();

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

    McImageMetadata imageMetadata;

    ImgioImage imageData;
    if (!_ReadImage(filePath, m_assetReader, &imageData, false, imageMetadata.usedChannels,
                    m_greyscaleChannelToRgb, nullptr) ||
        imageData.format == ImgioFormat::Unsupported)
    {
      return nullptr;
    }

    GB_LOG("read image \"{}\" ({:.2f} MiB)", filePath, imageData.size * BYTES_TO_MIB);

    GiTextureChannelInfo channelInfo;
    bool isNormalized = _IsLikelyNormalMap(imageData);
    ImageUploadInfo uploadInfo = prepareImageUpload(imageData, keepHdr, isNormalized, channelInfo);

    return createImage(filePath, imageData, channelInfo, uploadInfo, imageMetadata, isNormalized, false, destroyImmediately);
  }

  GiImagePtr GiTextureManager::createImage(const char* filePath, const ImgioImage& imageData,
                                           const GiTextureChannelInfo& channelInfo, const ImageUploadInfo& uploadInfo,
                                           const McImageMetadata& imageMetadata, bool isNormalized,
                                           bool compactChannels, bool destroyImmediately)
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

    if (uploadInfo.format == CgpuImageFormat::Bc4Unorm ||
        uploadInfo.format == CgpuImageFormat::Bc5Unorm ||
        uploadInfo.format == CgpuImageFormat::Bc7Unorm ||
        uploadInfo.format == CgpuImageFormat::Bc7UnormSrgb)
    {
      GB_DEBUG("compressed image \"{}\" to {} ({:.2f} MiB -> {:.2f} MiB)", filePath,
        _ImageFormatName(uploadInfo.format), _ToMib(imageData.size), _ToMib(uploadInfo.size));
    }

    m_fileCache[filePath] = {
      .image = std::weak_ptr<CgpuImage>(image),
      .imageMetadata = imageMetadata,
      .channelInfo = channelInfo,
      .isNormalized = isNormalized,
      .compactChannels = compactChannels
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
                                                 const std::vector<McImageMetadata>& imageMetadata,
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
      McImageMetadata imageMetadata;
      GiTextureChannelInfo channelInfo;
      bool isNormalized = false;
      bool compactChannels = true;
    };

    std::vector<ResourceLoadInfo> loadInfos(texCount);
    std::vector<LoadRequest> loadRequests;
    std::unordered_map<std::string, int32_t> pathToRequest;

    auto requestImage = [&](const std::string& path, bool isUvTile, const McImageMetadata& metadata) -> int32_t {
      auto it = pathToRequest.find(path);
      if (it != pathToRequest.end())
      {
        LoadRequest& request = loadRequests[it->second];
        if (isUvTile)
        {
          request.compactChannels = false;
        }

        if (request.imageMetadata.usedChannels == 0xFF || metadata.usedChannels == 0xFF)
        {
          request.imageMetadata.usedChannels = 0xFF;
        }
        else
        {
          request.imageMetadata.usedChannels |= metadata.usedChannels;
        }

        return it->second;
      }

      int32_t index = (int32_t) loadRequests.size();
      pathToRequest.emplace(path, index);
      loadRequests.push_back({ .path = path, .imageMetadata = metadata, .compactChannels = !isUvTile });
      return index;
    };

    // Collect images to load and resolve uv-tile layouts.
    for (size_t i = 0; i < texCount; i++)
    {
      const McTextureDescription& textureDescription = textureDescriptions[i];

      if (textureDescription.filePath.empty())
      {
        continue; // binary payload texture
      }

      McImageMetadata metadata = (i < imageMetadata.size()) ? imageMetadata[i] : McImageMetadata{};

      UvTileMask mask = _SplitUvTileMask(textureDescription.filePath);
      if (mask.mode == UvTileMode::None)
      {
        loadInfos[i].imageRequests.push_back(requestImage(textureDescription.filePath, false, metadata));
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
        info.imageRequests[size_t(y) * info.uvtileWidth + x] = requestImage(tile.path, true, metadata);
      }
    }

    std::vector<GiImagePtr> requestImages(loadRequests.size());
    std::vector<uint32_t> loadIndices;

    for (size_t i = 0; i < loadRequests.size(); i++)
    {
      LoadRequest& request = loadRequests[i];

      auto cacheResult = m_fileCache.find(request.path);
      if (cacheResult != m_fileCache.end())
      {
        GiImagePtr image = cacheResult->second.image.lock();
        if (image && _IsImageMetadataCompatible(request.imageMetadata, request.compactChannels,
                                                cacheResult->second.imageMetadata, cacheResult->second.compactChannels))
        {
          GB_DEBUG("found image \"{}\" in cache", request.path);
          request.channelInfo = cacheResult->second.channelInfo;
          request.isNormalized = cacheResult->second.isNormalized;
          requestImages[i] = image;
          continue;
        }
      }

      loadIndices.push_back((uint32_t) i);
    }

    // Load images in parallel.
    std::mutex readyMutex;
    std::condition_variable readyCv;
    std::deque<uint32_t> readyIndices;
    uint32_t pendingLoads = (uint32_t) loadIndices.size();

    constexpr static uint32_t MAX_READY_LOADS = 16; // limit loads to prevent memory exhaustion.

    for (uint32_t i : loadIndices)
    {
      m_threadPool.submit([&, i]() {
        LoadRequest& request = loadRequests[i];

        bool success = _ReadImage(request.path.c_str(), m_assetReader, &request.imageData,
                                  request.compactChannels, request.imageMetadata.usedChannels, m_greyscaleChannelToRgb,
                                  &request.channelInfo) &&
                       request.imageData.format != ImgioFormat::Unsupported;

        if (success)
        {
          GB_LOG("read image \"{}\" ({:.2f} MiB)", request.path, request.imageData.size * BYTES_TO_MIB);

          request.isNormalized = _IsLikelyNormalMap(request.imageData);
          request.uploadInfo = prepareImageUpload(request.imageData, false, request.isNormalized, request.channelInfo);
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
      requestImages[i] = createImage(request.path.c_str(), request.imageData, request.channelInfo,
                                     request.uploadInfo, request.imageMetadata, request.isNormalized,
                                     request.compactChannels, false);
      request.imageData = {};
      request.uploadInfo = {};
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

        resource.images.reserve(size_t(info.uvtileWidth) * info.uvtileHeight);

        for (int32_t requestIndex : info.imageRequests)
        {
          GiImagePtr image = (requestIndex >= 0) ? requestImages[requestIndex] : nullptr;

          if (requestIndex >= 0 && loadRequests[requestIndex].isNormalized)
          {
            resource.isNormalized = true;
          }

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
        if (requestIndex >= 0)
        {
          resource.isNormalized = loadRequests[requestIndex].isNormalized;

          const GiTextureChannelInfo& channelInfo = loadRequests[requestIndex].channelInfo;
          resource.fallbacks = channelInfo.fallbacks;
          resource.channelMap = channelInfo.channelMap;
        }
      }

      if (!image)
      {
        GB_ERROR("failed to read image {} from path {}", i, textureResource.filePath);
        image = fallbackImage;
      }

      resource.images.push_back(image);
    }

    m_stager.flush();

    return true;
  }
}

#ifdef GI_TEST_EXECUTABLE
#include <doctest/doctest.h>

namespace
{
  using namespace gtl;

  ImgioImage _MakeTestImage(std::vector<uint8_t> data, ImgioFormat format = ImgioFormat::Rgba8Unorm)
  {
    ImgioImage image;
    image.format = format;
    uint32_t bytesPerPixel = ImgioGetFormatChannelCount(format) * ImgioGetFormatComponentSize(format);
    image.width = (uint32_t) (data.size() / bytesPerPixel);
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

  std::array<uint8_t, 4> _ChannelMap(uint8_t r, uint8_t g, uint8_t b, uint8_t a)
  {
    return { r, g, b, a };
  }
}

TEST_CASE("TextureManager.DropConstantAlphaChannelOfRgbaImage")
{
  ImgioImage image = _MakeTestImage({ 1, 2, 3, 10,  4, 5, 6, 10 });
  GiTextureChannelInfo channelInfo;

  _DropConstantChannels(image, 0xFF, channelInfo);

  CHECK(image.format == ImgioFormat::Rgb8Unorm);
  CHECK_EQ(image.data, (std::vector<uint8_t>{ 1, 2, 3, 4, 5, 6 }));
  CHECK_EQ(channelInfo.channelMap, _ChannelMap(0, 1, 2, 0xFF));
  CHECK_EQ(_UintFallbacks(channelInfo), (std::vector<uint32_t>{ 0, 0, 0, 10 }));
}

TEST_CASE("TextureManager.DropConstantAlphaChannelOfFloatImage")
{
  ImgioImage image = _MakeTestImage({
    0x00, 0x3C, 0x00, 0x40, 0x00, 0x38, 0x00, 0x3C,
    0x00, 0x40, 0x00, 0x3C, 0x00, 0x3A, 0x00, 0x3C
  }, ImgioFormat::Rgba16Float);
  GiTextureChannelInfo channelInfo;

  _DropConstantChannels(image, 0xFF, channelInfo);

  CHECK(image.format == ImgioFormat::Rgb16Float);
  CHECK_EQ(image.data.size(), 12u);
  CHECK_EQ(channelInfo.channelMap, _ChannelMap(0, 1, 2, 0xFF));

  const auto* fallbacks = std::get_if<std::array<float, 4>>(&channelInfo.fallbacks);
  REQUIRE(fallbacks);
  CHECK_EQ((*fallbacks)[3], 1.0f);
}

TEST_CASE("TextureManager.DropTrailingConstantChannels")
{
  // Both blue and alpha are constant, so only red and green are kept.
  ImgioImage image = _MakeTestImage({ 1, 2, 50, 200,  3, 4, 50, 200 });
  GiTextureChannelInfo channelInfo;

  _DropConstantChannels(image, 0xFF, channelInfo);

  CHECK(image.format == ImgioFormat::Rg8Unorm);
  CHECK_EQ(image.data, (std::vector<uint8_t>{ 1, 2, 3, 4 }));
  CHECK_EQ(channelInfo.channelMap, _ChannelMap(0, 1, 0xFF, 0xFF));
  CHECK_EQ(_UintFallbacks(channelInfo), (std::vector<uint32_t>{ 0, 0, 50, 200 }));
}

TEST_CASE("TextureManager.DropSandwichedConstantChannel")
{
  // Green is constant but followed by data channels.
  ImgioImage image = _MakeTestImage({ 1, 70, 3, 10,  4, 70, 6, 11 });
  GiTextureChannelInfo channelInfo;

  _DropConstantChannels(image, 0xFF, channelInfo);

  CHECK(image.format == ImgioFormat::Rgb8Unorm);
  CHECK_EQ(image.data, (std::vector<uint8_t>{ 1, 3, 10, 4, 6, 11 }));
  CHECK_EQ(channelInfo.channelMap, _ChannelMap(0, 0xFF, 1, 2));
  CHECK_EQ(_UintFallbacks(channelInfo), (std::vector<uint32_t>{ 0, 70, 0, 255 }));
}

TEST_CASE("TextureManager.DropSandwichedDataChannels")
{
  // D C D C: only red and blue contain data.
  ImgioImage image = _MakeTestImage({ 1, 20, 3, 40,  5, 20, 6, 40 });
  GiTextureChannelInfo channelInfo;

  _DropConstantChannels(image, 0xFF, channelInfo);

  CHECK(image.format == ImgioFormat::Rg8Unorm);
  CHECK_EQ(image.data, (std::vector<uint8_t>{ 1, 3, 5, 6 }));
  CHECK_EQ(channelInfo.channelMap, _ChannelMap(0, 0xFF, 1, 0xFF));
  CHECK_EQ(_UintFallbacks(channelInfo), (std::vector<uint32_t>{ 0, 20, 0, 40 }));
}

TEST_CASE("TextureManager.DropConstantChannelSuffix")
{
  // Only red contains data; the whole suffix is constant.
  ImgioImage image = _MakeTestImage({ 1, 70, 80, 90,  5, 70, 80, 90 });
  GiTextureChannelInfo channelInfo;

  _DropConstantChannels(image, 0xFF, channelInfo);

  CHECK(image.format == ImgioFormat::R8Unorm);
  CHECK_EQ(image.data, (std::vector<uint8_t>{ 1, 5 }));
  CHECK_EQ(channelInfo.channelMap, _ChannelMap(0, 0xFF, 0xFF, 0xFF));
  CHECK_EQ(_UintFallbacks(channelInfo), (std::vector<uint32_t>{ 0, 70, 80, 90 }));
}

TEST_CASE("TextureManager.DropConstantChannelOfRgbImage")
{
  ImgioImage image = _MakeTestImage({ 1, 2, 50,  3, 4, 50 }, ImgioFormat::Rgb8Unorm);
  GiTextureChannelInfo channelInfo;

  _DropConstantChannels(image, 0xFF, channelInfo);

  CHECK(image.format == ImgioFormat::Rg8Unorm);
  CHECK_EQ(image.data, (std::vector<uint8_t>{ 1, 2, 3, 4 }));
  CHECK_EQ(channelInfo.channelMap, _ChannelMap(0, 1, 0xFF, 0xFF));
  CHECK_EQ(_UintFallbacks(channelInfo), (std::vector<uint32_t>{ 0, 0, 50, 255 }));
}

TEST_CASE("TextureManager.DropLeadingConstantChannelOfRgbImage")
{
  ImgioImage image = _MakeTestImage({ 70, 2, 3,  70, 5, 6 }, ImgioFormat::Rgb8Unorm);
  GiTextureChannelInfo channelInfo;

  _DropConstantChannels(image, 0xFF, channelInfo);

  CHECK(image.format == ImgioFormat::Rg8Unorm);
  CHECK_EQ(image.data, (std::vector<uint8_t>{ 2, 3, 5, 6 }));
  CHECK_EQ(channelInfo.channelMap, _ChannelMap(0xFF, 0, 1, 0xFF));
  CHECK_EQ(_UintFallbacks(channelInfo), (std::vector<uint32_t>{ 70, 0, 0, 255 }));
}

TEST_CASE("TextureManager.DropLeadingConstantChannelOfRgbaImage")
{
  ImgioImage image = _MakeTestImage({ 70, 2, 3, 4,  70, 5, 6, 7 });
  GiTextureChannelInfo channelInfo;

  _DropConstantChannels(image, 0xFF, channelInfo);

  CHECK(image.format == ImgioFormat::Rgb8Unorm);
  CHECK_EQ(image.data, (std::vector<uint8_t>{ 2, 3, 4, 5, 6, 7 }));
  CHECK_EQ(channelInfo.channelMap, _ChannelMap(0xFF, 0, 1, 2));
  CHECK_EQ(_UintFallbacks(channelInfo), (std::vector<uint32_t>{ 70, 0, 0, 255 }));
}

TEST_CASE("TextureManager.KeepImageWithoutConstantChannels")
{
  ImgioImage image = _MakeTestImage({ 1, 2, 3, 4,  5, 6, 7, 8 });
  GiTextureChannelInfo channelInfo;

  _DropConstantChannels(image, 0xFF, channelInfo);

  CHECK(image.format == ImgioFormat::Rgba8Unorm);
  CHECK_EQ(image.data, (std::vector<uint8_t>{ 1, 2, 3, 4, 5, 6, 7, 8 }));
  CHECK_EQ(channelInfo.channelMap, GI_CHANNEL_MAP_IDENTITY);
}

TEST_CASE("TextureManager.DropConstantChannelsOfFloatImage")
{
  // RGBA16F with R=1, G=2, B=0.5, A=1 and constant blue/alpha.
  ImgioImage image = _MakeTestImage({
    0x00, 0x3C, 0x00, 0x40, 0x00, 0x38, 0x00, 0x3C,
    0x00, 0x40, 0x00, 0x3C, 0x00, 0x38, 0x00, 0x3C
  }, ImgioFormat::Rgba16Float);
  GiTextureChannelInfo channelInfo;

  _DropConstantChannels(image, 0xFF, channelInfo);

  CHECK(image.format == ImgioFormat::Rg16Float);
  CHECK_EQ(channelInfo.channelMap, _ChannelMap(0, 1, 0xFF, 0xFF));

  const auto* fallbacks = std::get_if<std::array<float, 4>>(&channelInfo.fallbacks);
  REQUIRE(fallbacks);
  CHECK_EQ((*fallbacks)[2], 0.5f);
  CHECK_EQ((*fallbacks)[3], 1.0f);
}

TEST_CASE("TextureManager.KeepSingleChannelImage")
{
  ImgioImage image = _MakeTestImage({ 1, 2 }, ImgioFormat::R8Unorm);
  GiTextureChannelInfo channelInfo;

  _DropConstantChannels(image, 0xFF, channelInfo);

  CHECK(image.format == ImgioFormat::R8Unorm);
  CHECK_EQ(image.data, (std::vector<uint8_t>{ 1, 2 }));
  CHECK_EQ(channelInfo.channelMap, _ChannelMap(0, 1, 2, 3));
}

TEST_CASE("TextureManager.DropConstantChannelsOfFullyConstantImage")
{
  // Every channel is constant, so all but one are dropped. The pixel count is kept.
  ImgioImage image = _MakeTestImage({ 10, 20, 30, 40,  10, 20, 30, 40 });
  GiTextureChannelInfo channelInfo;

  _DropConstantChannels(image, 0xFF, channelInfo);

  CHECK_EQ(image.width, 2u);
  CHECK_EQ(image.height, 1u);
  CHECK(image.format == ImgioFormat::R8Unorm);
  CHECK_EQ(image.data, (std::vector<uint8_t>{ 10, 10 }));
  CHECK_EQ(channelInfo.channelMap, _ChannelMap(0, 0xFF, 0xFF, 0xFF));
  CHECK_EQ(_UintFallbacks(channelInfo), (std::vector<uint32_t>{ 0, 20, 30, 40 }));
}

TEST_CASE("TextureManager.DropUnusedChannels")
{
  ImgioImage image = _MakeTestImage({ 1, 2, 3, 4,  5, 6, 7, 8 });
  GiTextureChannelInfo channelInfo;

  _DropConstantChannels(image, 0x7, channelInfo);

  CHECK(image.format == ImgioFormat::Rgb8Unorm);
  CHECK_EQ(image.data, (std::vector<uint8_t>{ 1, 2, 3, 5, 6, 7 }));
  CHECK_EQ(channelInfo.channelMap, _ChannelMap(0, 1, 2, 0xFF));
  CHECK_EQ(_UintFallbacks(channelInfo), (std::vector<uint32_t>{ 0, 0, 0, 255 }));
}

TEST_CASE("TextureManager.DropUnusedMiddleChannel")
{
  ImgioImage image = _MakeTestImage({ 1, 2, 3, 4,  5, 6, 7, 8 });
  GiTextureChannelInfo channelInfo;

  _DropConstantChannels(image, 0x5, channelInfo);

  CHECK(image.format == ImgioFormat::Rg8Unorm);
  CHECK_EQ(image.data, (std::vector<uint8_t>{ 1, 3, 5, 7 }));
  CHECK_EQ(channelInfo.channelMap, _ChannelMap(0, 0xFF, 1, 0xFF));
  CHECK_EQ(_UintFallbacks(channelInfo), (std::vector<uint32_t>{ 0, 0, 0, 255 }));
}

TEST_CASE("TextureManager.DropAllUnusedChannelsButOne")
{
  ImgioImage image = _MakeTestImage({ 1, 2, 3, 4,  5, 6, 7, 8 });
  GiTextureChannelInfo channelInfo;

  _DropConstantChannels(image, 0x2, channelInfo);

  CHECK(image.format == ImgioFormat::R8Unorm);
  CHECK_EQ(image.data, (std::vector<uint8_t>{ 2, 6 }));
  CHECK_EQ(channelInfo.channelMap, _ChannelMap(0xFF, 0, 0xFF, 0xFF));
  CHECK_EQ(_UintFallbacks(channelInfo), (std::vector<uint32_t>{ 0, 0, 0, 255 }));
}

TEST_CASE("TextureManager.DropUsedConstantAndUnusedChannel")
{
  // R is data and used, G is constant and used, B is data but unused, A is constant and unused.
  ImgioImage image = _MakeTestImage({ 1, 70, 3, 10,  4, 70, 6, 10 });
  GiTextureChannelInfo channelInfo;

  std::array<GiChannelUsage, 4> channelUsage = _DropConstantChannels(image, 0x3, channelInfo);

  CHECK_EQ(_ChannelUsageToString(channelUsage, 4), "DCUC");
  CHECK(image.format == ImgioFormat::R8Unorm);
  CHECK_EQ(image.data, (std::vector<uint8_t>{ 1, 4 }));
  CHECK_EQ(channelInfo.channelMap, _ChannelMap(0, 0xFF, 0xFF, 0xFF));
  CHECK_EQ(_UintFallbacks(channelInfo), (std::vector<uint32_t>{ 0, 70, 0, 10 }));
}

TEST_CASE("TextureManager.DropUnusedChannelOfRgImage")
{
  ImgioImage image = _MakeTestImage({ 1, 2, 3, 4 }, ImgioFormat::Rg8Unorm);
  GiTextureChannelInfo channelInfo;

  _DropConstantChannels(image, 0x2, channelInfo);

  CHECK(image.format == ImgioFormat::R8Unorm);
  CHECK_EQ(image.data, (std::vector<uint8_t>{ 2, 4 }));
  CHECK_EQ(channelInfo.channelMap, _ChannelMap(0xFF, 0, 0xFF, 0xFF));
  CHECK_EQ(_UintFallbacks(channelInfo), (std::vector<uint32_t>{ 0, 0, 0, 255 }));
}

TEST_CASE("TextureManager.KeepAllUsedChannels")
{
  ImgioImage image = _MakeTestImage({ 1, 2, 3, 4,  5, 6, 7, 8 });
  GiTextureChannelInfo channelInfo;

  _DropConstantChannels(image, 0x0F, channelInfo);

  CHECK(image.format == ImgioFormat::Rgba8Unorm);
  CHECK_EQ(channelInfo.channelMap, GI_CHANNEL_MAP_IDENTITY);
}
#endif
