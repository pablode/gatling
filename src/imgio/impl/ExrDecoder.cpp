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

#include "ExrDecoder.h"
#include "ErrorCodes.h"
#include "Image.h"

#include <ImfChannelList.h>
#include <ImfFrameBuffer.h>
#include <ImfHeader.h>
#include <ImfInputFile.h>
#include <ImfIO.h>
#include <ImfMultiPartInputFile.h>
#include <half.h>

#include <algorithm>
#include <array>
#include <assert.h>
#include <cctype>
#include <cstring>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace
{
  constexpr int NO_SPECIAL_INDEX = 10000;

  class _MemStream : public Imf::IStream
  {
  private:
    const char* m_data;
    uint64_t m_size;
    uint64_t m_pos;

  public:
    _MemStream(const char* data, size_t size)
      : Imf::IStream("")
      , m_data(data)
      , m_size(size)
      , m_pos(0)
    {
    }

    bool read(char c[], int n) override
    {
      assert(m_data);
      if (m_pos + n > m_size)
      {
        return false;
      }
      memcpy(c, &m_data[m_pos], n);
      m_pos += n;
      return true;
    }

    uint64_t tellg() override
    {
      return m_pos;
    }

    void seekg(uint64_t pos) override
    {
      m_pos = pos;
    }
  };

  bool _EqualsIgnoreCase(std::string_view a, std::string_view b)
  {
    if (a.size() != b.size())
    {
      return false;
    }

    for (size_t i = 0; i < a.size(); i++)
    {
      if (std::tolower((unsigned char) a[i]) != std::tolower((unsigned char) b[i]))
      {
        return false;
      }
    }
    return true;
  }

  void _SplitChannelName(const std::string& name, std::string& layer, std::string& suffix)
  {
    const size_t dot = name.rfind('.');

    if (dot == std::string::npos)
    {
      layer.clear();
      suffix = name;
    }
    else
    {
      layer = name.substr(0, dot + 1); // the layer prefix includes the trailing dot
      suffix = name.substr(dot + 1);
    }
  }

  // OpenEXR stores channels in a name-sorted map, so there is no file order we could preserve.
  // Mirror OIIO's channel ordering (see exrinput.cpp).
  int _SpecialIndex(std::string_view suffix, bool xyz)
  {
    static constexpr std::array<std::string_view, 20> GENERAL = {
      "R", "Red", "G", "Green", "B", "Blue", "Y", "real", "imag", "A", "Alpha",
      "AR", "RA", "AG", "GA", "AB", "BA", "Z", "Depth", "Zback"
    };
    static constexpr std::array<std::string_view, 21> XYZ = {
      "R", "Red", "G", "Green", "B", "Blue", "X", "Y", "Z", "real", "imag", "A",
      "Alpha", "AR", "RA", "AG", "GA", "AB", "BA", "Depth", "Zback"
    };

    auto find = [suffix](const auto& names) {
      for (size_t i = 0; i < names.size(); i++)
      {
        if (_EqualsIgnoreCase(suffix, names[i]))
        {
          return (int) i;
        }
      }
      return NO_SPECIAL_INDEX;
    };

    return xyz ? find(XYZ) : find(GENERAL);
  }
}

namespace gtl
{
  namespace
  {
    struct _ExrLayout
    {
      Imath::Box2i dataWindow;
      std::array<std::string, 4> channelNames; // trailing slots empty
    };

    _ExrLayout _ReadLayout(const char* data, size_t size)
    {
      _ExrLayout layout;

      _MemStream headerStream(data, size);
      Imf::MultiPartInputFile headerFile(headerStream);
      const Imf::Header& header = headerFile.header(0);
      const Imf::ChannelList& channels = header.channels();

      layout.dataWindow = header.dataWindow();

      struct ChannelDesc
      {
        std::string name;
        std::string layer;
        std::string suffix;
        int specialIndex = NO_SPECIAL_INDEX;
      };

      std::vector<ChannelDesc> channelDescs;
      for (auto it = channels.begin(); it != channels.end(); ++it)
      {
        ChannelDesc desc;
        desc.name = it.name();
        _SplitChannelName(desc.name, desc.layer, desc.suffix);
        channelDescs.push_back(std::move(desc));
      }

      // Layers containing X and Y or Z are treated as normal maps and get a different order.
      for (ChannelDesc& desc : channelDescs)
      {
        bool hasX = false;
        bool hasYOrZ = false;
        for (const ChannelDesc& other : channelDescs)
        {
          if (other.layer != desc.layer)
          {
            continue;
          }
          hasX |= _EqualsIgnoreCase(other.suffix, "X");
          hasYOrZ |= _EqualsIgnoreCase(other.suffix, "Y") ||
                     _EqualsIgnoreCase(other.suffix, "Z");
        }
        desc.specialIndex = _SpecialIndex(desc.suffix, hasX && hasYOrZ);
      }

      std::sort(channelDescs.begin(), channelDescs.end(), [](const ChannelDesc& a, const ChannelDesc& b) {
        if (a.layer != b.layer)
        {
          return a.layer < b.layer;
        }
        if (a.specialIndex != b.specialIndex)
        {
          return a.specialIndex < b.specialIndex;
        }
        return a.suffix < b.suffix;
      });

      for (size_t i = 0; i < layout.channelNames.size() && i < channelDescs.size(); i++)
      {
        layout.channelNames[i] = channelDescs[i].name;
      }

      return layout;
    }

    uint32_t _FileChannelCount(const _ExrLayout& layout)
    {
      size_t fileChannelCount = 0;

      while (fileChannelCount < 4 && !layout.channelNames[fileChannelCount].empty())
      {
        fileChannelCount++;
      }

      return (uint32_t) fileChannelCount;
    }

    void _DecodeExr(const char* data, size_t size, ImgioImage* img)
    {
      const _ExrLayout layout = _ReadLayout(data, size);
      const Imath::Box2i& dw = layout.dataWindow;

      uint32_t fileChannelCount = _FileChannelCount(layout);
      uint32_t channelCount = std::max(fileChannelCount, 1u);

      switch (channelCount)
      {
      case 1:
        img->format = ImgioFormat::R16Float;
        break;
      case 2:
        img->format = ImgioFormat::Rg16Float;
        break;
      case 3:
        img->format = ImgioFormat::Rgb16Float;
        break;
      default:
        img->format = ImgioFormat::Rgba16Float;
        break;
      }

      img->width = (dw.max.x - dw.min.x + 1);
      img->height = (dw.max.y - dw.min.y + 1);

      const size_t xStride = channelCount * sizeof(half);
      img->size = size_t(img->width) * size_t(img->height) * xStride;
      img->data.resize(img->size);

      if (fileChannelCount > 0)
      {
        _MemStream stream(data, size);
        Imf::InputFile file(stream);

        const ptrdiff_t yStride = -(ptrdiff_t) (xStride * size_t(img->width));
        const ptrdiff_t baseOffset = (ptrdiff_t(dw.max.y) * ptrdiff_t(img->width) - ptrdiff_t(dw.min.x)) * ptrdiff_t(xStride);

        Imf::FrameBuffer frameBuffer;
        for (uint32_t slot = 0; slot < fileChannelCount; slot++)
        {
          const std::string& name = layout.channelNames[slot];

          char* base = (char*) img->data.data() + slot * sizeof(half) + baseOffset;
          frameBuffer.insert(name.c_str(), Imf::Slice(Imf::HALF, base, xStride, (size_t) yStride));
        }

        file.setFrameBuffer(frameBuffer);
        file.readPixels(dw.min.y, dw.max.y);
      }
    }
  }

  ImgioError ImgioExrDecoder::decode(size_t size, const void* data, ImgioImage* img)
  {
    // Do the signature check manually because we can't detect a mismatch based on the exception-based API.
    if (size < 4)
    {
      return ImgioError::CorruptData;
    }

    uint8_t signature[] = { 0x76, 0x2F, 0x31, 0x01 };
    if (memcmp(data, signature, 4))
    {
      return ImgioError::UnsupportedEncoding;
    }

    try
    {
      _DecodeExr(static_cast<const char*>(data), size, img);
    }
    catch (const std::exception&)
    {
      *img = {}; // free memory
      return ImgioError::Decode;
    }

    return ImgioError::None;
  }
}
