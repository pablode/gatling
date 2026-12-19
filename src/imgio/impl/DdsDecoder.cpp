//
// Copyright (C) 2026 Pablo Delgado Krämer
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

#include "DdsDecoder.h"
#include "ErrorCodes.h"
#include "Image.h"

#include <ddspp.h>

#include <algorithm>
#include <string.h>

namespace
{
  using namespace gtl;

  ImgioFormat _TranslateFormat(ddspp::DXGIFormat format)
  {
    switch (format)
    {
    case ddspp::R8G8B8A8_UNORM: return ImgioFormat::Rgba8Unorm;
    case ddspp::R8G8B8A8_UNORM_SRGB: return ImgioFormat::Rgba8Unorm;
    case ddspp::R32_FLOAT: return ImgioFormat::R32Float;
    case ddspp::BC1_UNORM: return ImgioFormat::Bc1Unorm;
    case ddspp::BC1_UNORM_SRGB: return ImgioFormat::Bc1UnormSrgb;
    case ddspp::BC2_UNORM: return ImgioFormat::Bc2Unorm;
    case ddspp::BC2_UNORM_SRGB: return ImgioFormat::Bc2UnormSrgb;
    case ddspp::BC3_UNORM: return ImgioFormat::Bc3Unorm;
    case ddspp::BC3_UNORM_SRGB: return ImgioFormat::Bc3UnormSrgb;
    case ddspp::BC4_UNORM: return ImgioFormat::Bc4Unorm;
    case ddspp::BC4_SNORM: return ImgioFormat::Bc4Snorm;
    case ddspp::BC5_UNORM: return ImgioFormat::Bc5Unorm;
    case ddspp::BC5_SNORM: return ImgioFormat::Bc5Snorm;
    case ddspp::BC7_UNORM: return ImgioFormat::Bc7Unorm;
    case ddspp::BC7_UNORM_SRGB: return ImgioFormat::Bc7UnormSrgb;
    default: return ImgioFormat::Unsupported;
    };
  }

  uint32_t _GetChannelCount(ddspp::DXGIFormat format)
  {
    switch (format)
    {
    case ddspp::R32_FLOAT:
    case ddspp::BC4_UNORM:
    case ddspp::BC4_SNORM:
      return 1;
    case ddspp::BC5_UNORM:
    case ddspp::BC5_SNORM:
      return 2;
    default:
      return 4;
    }
  }
}

namespace gtl
{
  ImgioError ImgioDdsDecoder::decode(size_t size, const void* data, ImgioImage* img)
  {
    if (size < sizeof(ddspp::DDS_MAGIC))
    {
      return ImgioError::UnsupportedEncoding;
    }

    const uint8_t* bytes = (const uint8_t*) data;

    uint32_t magic;
    memcpy(&magic, bytes, sizeof(magic));
    if (magic != ddspp::DDS_MAGIC)
    {
      return ImgioError::UnsupportedEncoding;
    }

    if (size < sizeof(ddspp::DDS_MAGIC) + sizeof(ddspp::Header))
    {
      return ImgioError::CorruptData;
    }

    // ddspp unconditionally reads the DX10 header extension, so zero-pad short inputs.
    uint8_t headerData[ddspp::MAX_HEADER_SIZE] = {};
    memcpy(headerData, bytes, std::min(size, sizeof(headerData)));

    ddspp::Descriptor desc;
    if (ddspp::decode_header(headerData, desc) != ddspp::Result::Success)
    {
      return ImgioError::CorruptData;
    }

    if (desc.type != ddspp::Texture2D || desc.arraySize != 1)
    {
      return ImgioError::UnsupportedFeature;
    }

    ImgioFormat format = _TranslateFormat(desc.format);
    if (format == ImgioFormat::Unsupported)
    {
      return ImgioError::UnsupportedFeature;
    }

    if (desc.headerSize > size || desc.blockWidth == 0 || desc.blockHeight == 0 || desc.bitsPerPixelOrBlock < 8)
    {
      return ImgioError::CorruptData;
    }

    uint64_t blocksX = (uint64_t(desc.width) + desc.blockWidth - 1) / desc.blockWidth;
    uint64_t blocksY = (uint64_t(desc.height) + desc.blockHeight - 1) / desc.blockHeight;
    uint64_t bytesPerBlock = desc.bitsPerPixelOrBlock / 8;

    if (blocksX == 0 || blocksY == 0 || bytesPerBlock > UINT64_MAX / blocksX)
    {
      return ImgioError::CorruptData;
    }

    uint64_t rowBytes = blocksX * bytesPerBlock;
    if (blocksY > UINT64_MAX / rowBytes)
    {
      return ImgioError::CorruptData;
    }

    uint64_t mip0Size = rowBytes * blocksY;
    size_t availableSize = size - desc.headerSize;
    if (mip0Size > availableSize)
    {
      return ImgioError::CorruptData;
    }

    const uint8_t* mip0Data = &bytes[desc.headerSize];

    img->format = format;
    img->colorSpace = desc.srgb ? ImgioColorSpace::Srgb : ImgioColorSpace::Default;
    img->width = desc.width;
    img->height = desc.height;
    img->channelCount = _GetChannelCount(desc.format);
    img->size = (size_t) mip0Size;
    img->data.assign(mip0Data, mip0Data + mip0Size);

    return ImgioError::None;
  }
}
