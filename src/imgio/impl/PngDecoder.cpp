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
    for (uint32_t i = 0; i < img->height / 2; i++)
    for (uint32_t j = 0; j < img->width; j++)
    for (uint32_t k = 0; k < 4; k++)
    {
      uint32_t ipix = (i * img->width + j) * 4;
      uint32_t opix = ((img->height - i - 1) * img->width + j) * 4;

      std::swap(img->data[ipix + k], img->data[opix + k]);
    }
  }

  ImgioError ImgioPngDecoder::decode(size_t size, const void* data, ImgioImage* img)
  {
    int err;

    spng_ctx* ctx = spng_ctx_new(0);

    err = spng_set_png_buffer(ctx, data, size);
    if (err != SPNG_OK)
    {
      goto fail;
    }

    err = spng_decoded_image_size(ctx, SPNG_FMT_RGBA8, &img->size);
    if (err != SPNG_OK)
    {
      goto fail;
    }

    img->data.resize(img->size);

    err = spng_decode_image(ctx, &img->data[0], img->size, SPNG_FMT_RGBA8, 0);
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

    img->width = ihdr.width;
    img->height = ihdr.height;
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
