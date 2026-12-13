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

#include "PngDecoder.h"
#include "ErrorCodes.h"
#include "Image.h"

#include <stdlib.h>
#include <spng.h>

#include <algorithm>
#include <cctype>
#include <string>

namespace gtl
{
  static ImgioColorSpace _ReadColorSpace(spng_ctx* ctx)
  {
    uint8_t renderingIntent;
    if (spng_get_srgb(ctx, &renderingIntent) == SPNG_OK)
    {
      return ImgioColorSpace::Srgb;
    }

    spng_iccp iccp;
    if (spng_get_iccp(ctx, &iccp) == SPNG_OK)
    {
      std::string profileName = iccp.profile_name;
      std::transform(profileName.begin(), profileName.end(), profileName.begin(),
                     [](unsigned char c) { return (char) std::tolower(c); });

      return profileName.find("srgb") != std::string::npos ? ImgioColorSpace::Srgb : ImgioColorSpace::Other;
    }

    double gamma;
    if (spng_get_gama(ctx, &gamma) == SPNG_OK && gamma == 1.0)
    {
      return ImgioColorSpace::Linear;
    }

    return ImgioColorSpace::Default;
  }

  static void _FlipImage(ImgioImage* img)
  {
    uint32_t channelCount = img->channelCount;

    for (uint32_t i = 0; i < img->height / 2; i++)
    for (uint32_t j = 0; j < img->width; j++)
    for (uint32_t k = 0; k < channelCount; k++)
    {
      uint32_t ipix = (i * img->width + j) * channelCount;
      uint32_t opix = ((img->height - i - 1) * img->width + j) * channelCount;

      std::swap(img->data[ipix + k], img->data[opix + k]);
    }
  }

  ImgioError ImgioPngDecoder::decode(size_t size, const void* data, ImgioImage* img)
  {
    int err;
    int pixelFormat = SPNG_FMT_RGBA8;
    uint32_t channelCount = 4;
    bool compactChannels = false;

    spng_ctx* ctx = spng_ctx_new(0);

    err = spng_set_png_buffer(ctx, data, size);
    if (err != SPNG_OK)
    {
      goto fail;
    }

    spng_ihdr ihdr;
    err = spng_get_ihdr(ctx, &ihdr);
    if (err != SPNG_OK)
    {
      goto fail;
    }

    switch (ihdr.color_type)
    {
    case SPNG_COLOR_TYPE_GRAYSCALE:
      channelCount = 1;
      if (ihdr.bit_depth <= 8)
      {
        pixelFormat = SPNG_FMT_G8;
      }
      else
      {
        // The G8 output format is limited to 8-bit greyscale sources.
        pixelFormat = SPNG_FMT_RGBA8;
        compactChannels = true;
      }
      break;
    case SPNG_COLOR_TYPE_GRAYSCALE_ALPHA:
      // The GA8 output format is limited to greyscale sources with a tRNS chunk.
      pixelFormat = SPNG_FMT_RGBA8;
      channelCount = 2;
      compactChannels = true;
      break;
    case SPNG_COLOR_TYPE_TRUECOLOR:
    case SPNG_COLOR_TYPE_INDEXED:
      pixelFormat = SPNG_FMT_RGB8;
      channelCount = 3;
      break;
    case SPNG_COLOR_TYPE_TRUECOLOR_ALPHA:
      pixelFormat = SPNG_FMT_RGBA8;
      channelCount = 4;
      break;
    default:
      err = SPNG_EINVAL;
      goto fail;
    }

    err = spng_decoded_image_size(ctx, pixelFormat, &img->size);
    if (err != SPNG_OK)
    {
      goto fail;
    }

    img->data.resize(img->size);

    err = spng_decode_image(ctx, &img->data[0], img->size, pixelFormat, 0);
    if (err != SPNG_OK)
    {
      goto fail;
    }

    if (compactChannels)
    {
      size_t pixelCount = size_t(ihdr.width) * ihdr.height;
      std::vector<uint8_t> compactedData(pixelCount * channelCount);

      for (size_t i = 0; i < pixelCount; i++)
      {
        const uint8_t* src = &img->data[i * 4];
        uint8_t* dst = &compactedData[i * channelCount];

        dst[0] = src[0];

        if (channelCount == 2)
        {
          dst[1] = src[3];
        }
      }

      img->data = std::move(compactedData);
      img->size = img->data.size();
    }

    img->width = ihdr.width;
    img->height = ihdr.height;
    img->channelCount = channelCount;
    img->format = ImgioFormat::Rgba8Unorm;
    img->colorSpace = _ReadColorSpace(ctx);

    spng_ctx_free(ctx);

    _FlipImage(img);

    return ImgioError::None;

  fail:
    *img = {}; // free memory

    spng_ctx_free(ctx);

    if (err == SPNG_ESIGNATURE)
    {
      return ImgioError::UnsupportedEncoding;
    }
    else if (err == SPNG_IO_ERROR || err == SPNG_IO_EOF)
    {
      return ImgioError::CorruptData;
    }
    else
    {
      return ImgioError::Decode;
    }
  }
}
