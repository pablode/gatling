//
// Copyright (C) 2024 Pablo Delgado Krämer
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

#include "TiffDecoder.h"
#include "ErrorCodes.h"
#include "Image.h"

#include <tiffio.h>
#include <tiffio.hxx>

#include <sstream>
#include <atomic>
#include <vector>

namespace gtl
{
  static std::atomic<bool> s_installedErrorHandler = false;

  void _SilentErrorHandler(const char* module, const char* fmt, va_list ap)
  {
    // Don't log to stderr.
  }

  ImgioError ImgioTiffDecoder::decode(size_t size, const void* data, ImgioImage* img)
  {
    if (!s_installedErrorHandler.exchange(true))
    {
      TIFFSetErrorHandler(_SilentErrorHandler);
    }

    const auto cData = (char*) data;
    std::istringstream stream(std::string(cData, cData + size)); // FIXME: don't copy; use custom istream

    TIFF* tiff = TIFFStreamOpen("MemTIFF", &stream);
    if (!tiff)
    {
      return ImgioError::UnsupportedEncoding;
    }

    if (!TIFFGetField(tiff, TIFFTAG_IMAGEWIDTH, &img->width) ||
        !TIFFGetField(tiff, TIFFTAG_IMAGELENGTH, &img->height) ||
        img->width == 0 ||
        img->height == 0)
    {
      TIFFClose(tiff);
      return ImgioError::Decode;
    }

    uint16_t photometric = PHOTOMETRIC_MINISBLACK;
    TIFFGetField(tiff, TIFFTAG_PHOTOMETRIC, &photometric);

    uint16_t extraSampleCount = 0;
    uint16_t* extraSampleTypes = nullptr;
    bool hasAlpha = false;

    if (TIFFGetField(tiff, TIFFTAG_EXTRASAMPLES, &extraSampleCount, &extraSampleTypes))
    {
      for (uint16_t i = 0; i < extraSampleCount; i++)
      {
        if (extraSampleTypes[i] == EXTRASAMPLE_ASSOCALPHA ||
            extraSampleTypes[i] == EXTRASAMPLE_UNASSALPHA)
        {
          hasAlpha = true;
          break;
        }
      }
    }

    bool isGreyscale = (photometric == PHOTOMETRIC_MINISBLACK || photometric == PHOTOMETRIC_MINISWHITE);
    uint32_t channelCount = (isGreyscale ? 1 : 3) + (hasAlpha ? 1 : 0);

    size_t pixelCount = size_t(img->width) * img->height;
    std::vector<uint32_t> rgbaData(pixelCount);

    int result = TIFFReadRGBAImageOriented(tiff, img->width, img->height, rgbaData.data(), ORIENTATION_BOTLEFT, 1);

    TIFFClose(tiff);

    if (!result)
    {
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

    img->size = pixelCount * channelCount;
    img->data.resize(img->size);

    for (size_t i = 0; i < pixelCount; i++)
    {
      uint32_t pixel = rgbaData[i];
      uint8_t* dst = &img->data[i * channelCount];

      if (isGreyscale)
      {
        dst[0] = TIFFGetR(pixel);

        if (hasAlpha)
        {
          dst[1] = TIFFGetA(pixel);
        }
      }
      else
      {
        dst[0] = TIFFGetR(pixel);
        dst[1] = TIFFGetG(pixel);
        dst[2] = TIFFGetB(pixel);

        if (hasAlpha)
        {
          dst[3] = TIFFGetA(pixel);
        }
      }
    }

    return ImgioError::None;
  }
}
