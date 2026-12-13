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
#include "Imgio.h"

#include <stdlib.h>
#include <spng.h>

namespace gtl
{
  static void _FlipImage(ImgioImage* img)
  {
    uint32_t channelCount = ImgioGetFormatChannelCount(img->format);

    for (uint32_t i = 0; i < img->height / 2; i++)
    for (uint32_t j = 0; j < img->width; j++)
    for (uint32_t k = 0; k < channelCount; k++)
    {
      uint32_t ipix = (i * img->width + j) * channelCount;
      uint32_t opix = ((img->height - i - 1) * img->width + j) * channelCount;

      std::swap(img->data[ipix + k], img->data[opix + k]);
    }
  }

  static void _Convert16BitTo8Bit(ImgioImage* img)
  {
    size_t sampleCount = img->size / 2;
    uint8_t* data = img->data.data();

    // SPNG_FMT_RAW stores 16-bit samples in big-endian byte order.
    for (size_t i = 0; i < sampleCount; i++)
    {
      data[i] = data[i * 2];
    }

    img->size = sampleCount;
    img->data.resize(img->size);
  }

  ImgioError ImgioPngDecoder::decode(size_t size, const void* data, ImgioImage* img)
  {
    int err;
    int pixelFormat;
    ImgioFormat format;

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
      format = ImgioFormat::R8Unorm;
      pixelFormat = (ihdr.bit_depth <= 8) ? SPNG_FMT_G8 : SPNG_FMT_RAW;
      break;
    case SPNG_COLOR_TYPE_GRAYSCALE_ALPHA:
      format = ImgioFormat::Rg8Unorm;
      pixelFormat = SPNG_FMT_RAW;
      break;
    case SPNG_COLOR_TYPE_TRUECOLOR:
    case SPNG_COLOR_TYPE_INDEXED:
      format = ImgioFormat::Rgb8Unorm;
      pixelFormat = SPNG_FMT_RGB8;
      break;
    case SPNG_COLOR_TYPE_TRUECOLOR_ALPHA:
      format = ImgioFormat::Rgba8Unorm;
      pixelFormat = SPNG_FMT_RGBA8;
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

    img->width = ihdr.width;
    img->height = ihdr.height;
    img->format = format;

    if (pixelFormat == SPNG_FMT_RAW && ihdr.bit_depth == 16)
    {
      _Convert16BitTo8Bit(img);
    }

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
