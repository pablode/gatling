//
// Copyright (C) 2019 Pablo Delgado Krämer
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

#include "Imgio.h"
#include "PngDecoder.h"
#include "JpegDecoder.h"
#include "ExrDecoder.h"
#include "HdrDecoder.h"
#include "TiffDecoder.h"
#include "TgaDecoder.h"
#include "DdsDecoder.h"

#include <gtl/gb/Log.h>

namespace gtl
{
  uint32_t ImgioGetFormatComponentSize(ImgioFormat format)
  {
    switch (format)
    {
    case ImgioFormat::R8Unorm:
    case ImgioFormat::Rg8Unorm:
    case ImgioFormat::Rgb8Unorm:
    case ImgioFormat::Rgba8Unorm:
      return 1;
    case ImgioFormat::R16Float:
    case ImgioFormat::Rg16Float:
    case ImgioFormat::Rgb16Float:
    case ImgioFormat::Rgba16Float:
      return 2;
    case ImgioFormat::R32Float:
      return 4;
    default:
      GB_FATAL("image format without component size");
    }
  }

  uint32_t ImgioGetFormatChannelCount(ImgioFormat format)
  {
    switch (format)
    {
    case ImgioFormat::R8Unorm:
    case ImgioFormat::R16Float:
    case ImgioFormat::R32Float:
    case ImgioFormat::Bc4Unorm:
    case ImgioFormat::Bc4Snorm:
      return 1;
    case ImgioFormat::Rg8Unorm:
    case ImgioFormat::Rg16Float:
    case ImgioFormat::Bc5Unorm:
    case ImgioFormat::Bc5Snorm:
      return 2;
    case ImgioFormat::Rgb8Unorm:
    case ImgioFormat::Rgb16Float:
      return 3;
    case ImgioFormat::Rgba8Unorm:
    case ImgioFormat::Rgba16Float:
    case ImgioFormat::Bc1Unorm:
    case ImgioFormat::Bc1UnormSrgb:
    case ImgioFormat::Bc2Unorm:
    case ImgioFormat::Bc2UnormSrgb:
    case ImgioFormat::Bc3Unorm:
    case ImgioFormat::Bc3UnormSrgb:
    case ImgioFormat::Bc7Unorm:
    case ImgioFormat::Bc7UnormSrgb:
      return 4;
    default:
      GB_FATAL("image format without channel count");
    }
  }

  ImgioError ImgioLoadImage(const void* data, size_t size, ImgioImage* img)
  {
    ImgioError r = ImgioPngDecoder::decode(size, data, img);

    if (r == ImgioError::UnsupportedEncoding)
    {
      r = ImgioJpegDecoder::decode(size, data, img);
    }

    if (r == ImgioError::UnsupportedEncoding)
    {
      r = ImgioExrDecoder::decode(size, data, img);
    }

    if (r == ImgioError::UnsupportedEncoding)
    {
      r = ImgioHdrDecoder::decode(size, data, img);
    }

    if (r == ImgioError::UnsupportedEncoding)
    {
      r = ImgioTiffDecoder::decode(size, data, img);
    }

    if (r == ImgioError::UnsupportedEncoding)
    {
      r = ImgioTgaDecoder::decode(size, data, img);
    }

    if (r == ImgioError::UnsupportedEncoding)
    {
      r = ImgioDdsDecoder::decode(size, data, img);
    }

    return r;
  }
}
