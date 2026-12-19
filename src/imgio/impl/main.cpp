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

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <array>
#include <half.h>

#include <gtl/gb/File.h>
#include <gtl/gb/Fmt.h>

#include "Imgio.h"

using namespace gtl;

void _LoadImage(const char* fileName, const std::vector<uint8_t>& ref, ImgioFormat format)
{
  ImgioImage img;
  std::vector<uint8_t> fileData;
  std::string filePath = GB_FMT("{}/{}", IMGIO_TESTENV_DIR, fileName);

  CAPTURE(std::string(fileName));
  REQUIRE(gbFileRead(filePath.c_str(), fileData));
  CHECK_EQ(ImgioLoadImage(&fileData[0], fileData.size(), &img), ImgioError::None);
  CHECK_EQ(img.format, format);
  CHECK_EQ(img.size, img.data.size());
  CHECK_EQ(img.data, ref);
}

void _LoadImageHdr(const char* fileName, const std::vector<half>& ref, ImgioFormat format)
{
  ImgioImage img;
  std::vector<uint8_t> fileData;
  std::string filePath = GB_FMT("{}/{}", IMGIO_TESTENV_DIR, fileName);

  CAPTURE(std::string(fileName));
  REQUIRE(gbFileRead(filePath.c_str(), fileData));
  REQUIRE_EQ(ImgioLoadImage(&fileData[0], fileData.size(), &img), ImgioError::None);
  CHECK_EQ(img.format, format);

  std::vector<uint8_t> refBytes(ref.size() * sizeof(half));
  memcpy(refBytes.data(), ref.data(), refBytes.size());
  CHECK_EQ(img.data, refBytes);
}

ImgioImage _LoadImageInfo(const char* fileName)
{
  ImgioImage img;
  std::vector<uint8_t> fileData;
  std::string filePath = GB_FMT("{}/{}", IMGIO_TESTENV_DIR, fileName);

  CAPTURE(std::string(fileName));
  REQUIRE(gbFileRead(filePath.c_str(), fileData));
  REQUIRE_EQ(ImgioLoadImage(&fileData[0], fileData.size(), &img), ImgioError::None);
  return img;
}

static const std::vector<uint8_t> REF_1C = {128, 64, 255, 0};

static const std::vector<uint8_t> REF_2C = {128, 64, 64, 32, 255, 255, 0, 128};

static const std::vector<uint8_t> REF_3C = {255,   0,   0,  // red
                                              0,   0, 255,  // blue
                                            255, 255, 255,  // white
                                              0, 255,   0}; // green

static const std::vector<uint8_t> REF_3C_JPG = {254,   0,   0,  // red
                                                  0,   0, 254,  // blue
                                                255, 255, 255,  // white
                                                  1, 255,   1}; // green

static const std::vector<uint8_t> REF_3C_ALPHA = {255,   0,   0, 255,
                                                    0,   0, 255, 255,
                                                  255, 255, 255, 255,
                                                    0, 255,   0, 255};

static const std::vector<uint8_t> REF_BC1 = { 0,  1,  2,  3,  4,  5,  6,  7,
                                              8,  9, 10, 11, 12, 13, 14, 15,
                                             16, 17, 18, 19, 20, 21, 22, 23,
                                             24, 25, 26, 27, 28, 29, 30, 31};

static const std::vector<uint8_t> REF_BC7 = { 0,  1,  2,  3,  4,  5,  6,  7,
                                              8,  9, 10, 11, 12, 13, 14, 15};

static const std::vector<uint8_t> REF_R32F = { 0x00, 0x00, 0x00, 0x3F,
                                               0x00, 0x00, 0x80, 0x3F};

TEST_CASE("Load.Png")
{
  _LoadImage("4c.png", REF_3C, ImgioFormat::Rgb8Unorm);
  _LoadImage("2c.png", REF_2C, ImgioFormat::Rg8Unorm);
  _LoadImage("1c.png", REF_1C, ImgioFormat::R8Unorm);
}

TEST_CASE("Load.Tiff")
{
  _LoadImage("4c.tiff", REF_3C, ImgioFormat::Rgb8Unorm);
  _LoadImage("2c.tiff", REF_2C, ImgioFormat::Rg8Unorm);
  _LoadImage("1c.tiff", REF_1C, ImgioFormat::R8Unorm);
}

TEST_CASE("Load.Hdr")
{
  _LoadImageHdr("4c.hdr", { half(1.0f), half(0.0f), half(0.0f), half(1.0f),    // red
                             half(0.0f), half(0.0f), half(1.0f), half(1.0f),    // blue
                             half(1.0f), half(1.0f), half(1.0f), half(1.0f),    // white
                             half(0.0f), half(1.0f), half(0.0f), half(1.0f) },  // green
                 ImgioFormat::Rgba16Float);
}

TEST_CASE("Load.Jpg")
{
  _LoadImage("4c.jpg", REF_3C_JPG, ImgioFormat::Rgb8Unorm);
  _LoadImage("1c.jpg", REF_1C, ImgioFormat::R8Unorm);
}

TEST_CASE("Load.Tga")
{
  _LoadImage("4c.tga", REF_3C, ImgioFormat::Rgb8Unorm);
  _LoadImage("2c.tga", REF_2C, ImgioFormat::Rg8Unorm);
  _LoadImage("1c.tga", REF_1C, ImgioFormat::R8Unorm);
}

TEST_CASE("Load.Dds")
{
  _LoadImage("4c.dds", REF_3C_ALPHA, ImgioFormat::Rgba8Unorm);

  ImgioImage bc1 = _LoadImageInfo("4c_bc1.dds");
  CHECK_EQ(bc1.format, ImgioFormat::Bc1Unorm);
  CHECK_EQ(bc1.width, 5u);
  CHECK_EQ(bc1.height, 5u);
  CHECK_EQ(bc1.data, REF_BC1);

  ImgioImage bc7 = _LoadImageInfo("4c_bc7_srgb.dds");
  CHECK_EQ(bc7.format, ImgioFormat::Bc7UnormSrgb);
  CHECK_EQ(bc7.width, 4u);
  CHECK_EQ(bc7.height, 4u);
  CHECK_EQ(bc7.data, REF_BC7);

  ImgioImage r32f = _LoadImageInfo("1c_r32f.dds");
  CHECK_EQ(r32f.format, ImgioFormat::R32Float);
  CHECK_EQ(r32f.width, 2u);
  CHECK_EQ(r32f.height, 1u);
  CHECK_EQ(r32f.data, REF_R32F);
}

// Channels are assigned to the output in canonical channel order (layer, well-known suffix
// priority, name), matching OIIO and thus Houdini (Karma). Only the channels present in the
// file are kept.
TEST_CASE("Load.ExrChannelMapping")
{
  struct ExrChannelTest
  {
    const char* fileName;
    ImgioFormat format;
    std::vector<half> ref;
  };

  const ExrChannelTest cases[] = {
    // R
    { "1c_r_range.exr", ImgioFormat::R16Float,
      { half(-0.5f), half(1.0f), half(2.5f), half(0.25f) } },
    // Y (no special meaning; first channel)
    { "1c_y.exr", ImgioFormat::R16Float,
      { half(0.5f), half(0.25f), half(0.0f), half(1.0f) } },
    // A (no special meaning; first channel)
    { "1c_a.exr", ImgioFormat::R16Float,
      { half(0.5f), half(0.25f), half(0.0f), half(1.0f) } },
    // R G
    { "2c_rg.exr", ImgioFormat::Rg16Float,
      { half(0.75f), half(0.25f), half(0.75f), half(0.25f),
        half(0.75f), half(0.25f), half(0.75f), half(0.25f) } },
    // Z NX (canonical order: Z, NX)
    { "2c_z_nx.exr", ImgioFormat::Rg16Float,
      { half(0.75f), half(0.25f), half(0.75f), half(0.25f),
        half(0.75f), half(0.25f), half(0.75f), half(0.25f) } },
    // RY BY (canonical order: BY, RY)
    { "2c_ry_by.exr", ImgioFormat::Rg16Float,
      { half(0.25f), half(0.75f), half(0.25f), half(0.75f),
        half(0.25f), half(0.75f), half(0.25f), half(0.75f) } },
    // Y A
    { "2c_y_a.exr", ImgioFormat::Rg16Float,
      { half(0.75f), half(0.25f), half(0.75f), half(0.25f),
        half(0.75f), half(0.25f), half(0.75f), half(0.25f) } },
    // diffuse.R (layer prefix)
    { "1c_layer.exr", ImgioFormat::R16Float,
      { half(0.5f), half(0.25f), half(0.0f), half(1.0f) } },
    // X Y Z (normal-map layer: X/Y/Z order instead of the default Y/Z/X)
    { "3c_xyz.exr", ImgioFormat::Rgb16Float,
      { half(0.75f), half(0.5f), half(0.25f), half(0.75f), half(0.5f), half(0.25f),
        half(0.75f), half(0.5f), half(0.25f), half(0.75f), half(0.5f), half(0.25f) } },
  };

  for (const ExrChannelTest& testCase : cases)
  {
    CAPTURE(testCase.fileName);

    _LoadImageHdr(testCase.fileName, testCase.ref, testCase.format);
  }
}

TEST_CASE("LoadHdr.Exr")
{
  _LoadImageHdr("4c.exr", { half(1.0f), half(0.0f), half(0.0f),    // red
                            half(0.0f), half(0.0f), half(1.0f),    // blue
                            half(1.0f), half(1.0f), half(1.0f),    // white
                            half(0.0f), half(1.0f), half(0.0f) },  // green
                 ImgioFormat::Rgb16Float);
}

TEST_CASE("Load.ExrLongChannelNames")
{
  _LoadImageHdr("3c_long.exr", { half(0.5f), half(0.25f), half(0.75f),
                                 half(0.5f), half(0.25f), half(0.75f),
                                 half(0.5f), half(0.25f), half(0.75f),
                                 half(0.5f), half(0.25f), half(0.75f) },
                 ImgioFormat::Rgb16Float);
}

TEST_CASE("LoadHdr.ExrChannelMapping")
{
  // 1c_a: 0.5, 0.25, 0, 1 in output order.
  _LoadImageHdr("1c_a.exr", { half(0.5f), half(0.25f), half(0.0f), half(1.0f) },
                 ImgioFormat::R16Float);

  // 2c_z_nx: Z=0.75, NX=0.25.
  _LoadImageHdr("2c_z_nx.exr", { half(0.75f), half(0.25f),
                                 half(0.75f), half(0.25f),
                                 half(0.75f), half(0.25f),
                                 half(0.75f), half(0.25f) },
                 ImgioFormat::Rg16Float);
}
