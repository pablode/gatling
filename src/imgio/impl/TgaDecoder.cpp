//
// Copyright (C) 2025 Pablo Delgado Krämer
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

#include "TgaDecoder.h"
#include "ErrorCodes.h"
#include "Image.h"

#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_STATIC
#define STBI_FAILURE_USERMSG
#define STBI_ONLY_TGA
#include <stb_image.h>

#include <string.h>
#include <limits.h>

namespace gtl
{
  ImgioError ImgioTgaDecoder::decode(size_t size, const void* data, ImgioImage* img)
  {
    stbi_set_flip_vertically_on_load(1);

    int width;
    int height;
    int channelCount;
    uint8_t* pixelData = stbi_load_from_memory((const stbi_uc*) data, (int) size, &width, &height, &channelCount, 0);
    if (!pixelData)
    {
      const char* reason = stbi_failure_reason();
      if (reason && strcmp(reason, "Image not of any known type, or corrupt") == 0)
      {
        return ImgioError::UnsupportedEncoding;
      }
      return ImgioError::Decode;
    }

    switch (channelCount)
    {
    case 1:
      img->format = ImgioFormat::R8Unorm;
      break;
    case 2:
      img->format = ImgioFormat::Rg8Unorm;
      break;
    case 3:
      img->format = ImgioFormat::Rgb8Unorm;
      break;
    default:
      img->format = ImgioFormat::Rgba8Unorm;
      break;
    }

    img->width = (uint32_t) width;
    img->height = (uint32_t) height;
    img->size = size_t(img->width) * img->height * channelCount;
    img->data.resize(img->size);
    memcpy(&img->data[0], pixelData, img->size);

    stbi_image_free(pixelData);
    return ImgioError::None;
  }
}
