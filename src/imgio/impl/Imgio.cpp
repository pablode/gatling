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

#include <stdlib.h>
#include <utility>

namespace
{
  using namespace gtl;

  // Mirror OIIO's gray_to_rgb behavior: a lone channel is replicated to RGB, and a
  // two-channel greyscale+alpha image becomes RRRA.
  void _ExpandGreyscaleChannels(ImgioImage* img)
  {
    if (img->format != ImgioFormat::Rgba8Unorm)
    {
      return;
    }

    if (img->channelCount != 1 && img->channelCount != 2)
    {
      return;
    }

    bool hasAlpha = img->channelCount == 2;
    uint32_t channelCount = hasAlpha ? 4 : 3;
    size_t pixelCount = size_t(img->width) * img->height;
    std::vector<uint8_t> expandedData(pixelCount * channelCount);

    for (size_t i = 0; i < pixelCount; i++)
    {
      const uint8_t* src = &img->data[i * img->channelCount];
      uint8_t* dst = &expandedData[i * channelCount];

      dst[0] = dst[1] = dst[2] = src[0];

      if (hasAlpha)
      {
        dst[3] = src[1];
      }
    }

    img->channelCount = channelCount;
    img->size = expandedData.size();
    img->data = std::move(expandedData);
  }
}

namespace gtl
{
  uint32_t ImgioGetFormatComponentSize(ImgioFormat format)
  {
    switch (format)
    {
    case ImgioFormat::Rgba8Unorm:
      return 1;
    case ImgioFormat::Rgba16Float:
      return 2;
    case ImgioFormat::R32Float:
      return 4;
    default:
      return 0;
    }
  }

  ImgioError ImgioLoadImage(const void* data, size_t size, ImgioImage* img, ImgioLoadFlags flags)
  {
    bool keepHdr = (flags & ImgioLoadFlags::KeepHdr) != ImgioLoadFlags::None;
    bool greyscaleChannelToRgb = (flags & ImgioLoadFlags::GreyscaleChannelToRgb) != ImgioLoadFlags::None;

    ImgioError r = ImgioPngDecoder::decode(size, data, img);
    if (r == ImgioError::None)
    {
      if (greyscaleChannelToRgb)
      {
        _ExpandGreyscaleChannels(img);
      }
      return r;
    }
    if (r != ImgioError::UnsupportedEncoding)
    {
      return r;
    }

    r = ImgioJpegDecoder::decode(size, data, img);
    if (r == ImgioError::None)
    {
      if (greyscaleChannelToRgb)
      {
        _ExpandGreyscaleChannels(img);
      }
      return r;
    }
    if (r != ImgioError::UnsupportedEncoding)
    {
      return r;
    }

    r = ImgioExrDecoder::decode(size, data, img, keepHdr, greyscaleChannelToRgb);
    if (r != ImgioError::UnsupportedEncoding)
    {
      return r;
    }

    r = ImgioHdrDecoder::decode(size, data, img, keepHdr);
    if (r != ImgioError::UnsupportedEncoding)
    {
      return r;
    }

    r = ImgioTiffDecoder::decode(size, data, img);
    if (r == ImgioError::None)
    {
      if (greyscaleChannelToRgb)
      {
        _ExpandGreyscaleChannels(img);
      }
      return r;
    }
    if (r != ImgioError::UnsupportedEncoding)
    {
      return r;
    }

    r = ImgioTgaDecoder::decode(size, data, img);
    if (r == ImgioError::None)
    {
      if (greyscaleChannelToRgb)
      {
        _ExpandGreyscaleChannels(img);
      }
      return r;
    }
    if (r != ImgioError::UnsupportedEncoding)
    {
      return r;
    }

    r = ImgioDdsDecoder::decode(size, data, img);
    return r;
  }
}
