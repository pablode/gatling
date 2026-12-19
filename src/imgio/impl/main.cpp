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

#include <filesystem>
#include <array>
#include <half.h>

#include "Imgio.h"

namespace fs = std::filesystem;
using namespace gtl;

bool _ReadFile(const fs::path& filePath, std::vector<uint8_t>& data)
{
  std::ifstream file(filePath, std::ios_base::in | std::ios_base::binary);
  if (!file.is_open())
  {
    return false;
  }
  file.seekg(0, std::ios_base::end);
  std::streampos size = file.tellg();
  if (size <= 0)
  {
    return false;
  }
  file.seekg(0, std::ios_base::beg);
  data.resize((size_t) size);
  file.read((char*) data.data(), (std::streamsize) data.size());
  return file.good();
}

void _LoadImage(const char* fileName, const std::vector<uint8_t>& ref, uint32_t channelCount,
                ImgioLoadFlags flags = ImgioLoadFlags::None)
{
  ImgioImage img;
  std::vector<uint8_t> fileData;

  CAPTURE(std::string(fileName));
  REQUIRE(_ReadFile(fs::path(IMGIO_TESTENV_DIR) / fileName, fileData));
  CHECK_EQ(ImgioLoadImage(&fileData[0], fileData.size(), &img, flags), ImgioError::None);
  CHECK_EQ(img.channelCount, channelCount);
  CHECK_EQ(img.size, img.data.size());
  CHECK_EQ(img.data, ref);
}

void _LoadImageHdr(const char* fileName, const std::vector<half>& ref, uint32_t channelCount,
                   ImgioLoadFlags flags = ImgioLoadFlags::None)
{
  ImgioImage img;
  std::vector<uint8_t> fileData;

  CAPTURE(std::string(fileName));
  REQUIRE(_ReadFile(fs::path(IMGIO_TESTENV_DIR) / fileName, fileData));
  REQUIRE_EQ(ImgioLoadImage(&fileData[0], fileData.size(), &img, flags | ImgioLoadFlags::KeepHdr), ImgioError::None);
  CHECK_EQ(img.format, ImgioFormat::Rgba16Float);
  CHECK_EQ(img.channelCount, channelCount);

  std::vector<uint8_t> refBytes(ref.size() * sizeof(half));
  memcpy(refBytes.data(), ref.data(), refBytes.size());
  CHECK_EQ(img.data, refBytes);
}

ImgioImage _LoadImageInfo(const char* fileName)
{
  ImgioImage img;
  std::vector<uint8_t> fileData;

  CAPTURE(std::string(fileName));
  REQUIRE(_ReadFile(fs::path(IMGIO_TESTENV_DIR) / fileName, fileData));
  REQUIRE_EQ(ImgioLoadImage(&fileData[0], fileData.size(), &img), ImgioError::None);
  return img;
}

ImgioColorSpace _LoadImageColorSpace(const char* fileName)
{
  return _LoadImageInfo(fileName).colorSpace;
}

static const std::vector<uint8_t> REF_1C = {128, 64, 255, 0};

static const std::vector<uint8_t> REF_1C_RGB = {128, 128, 128,  64,  64,  64,
                                                255, 255, 255,   0,   0,   0};

static const std::vector<uint8_t> REF_2C = {128, 64, 64, 32, 255, 255, 0, 128};

static const std::vector<uint8_t> REF_2C_RGBA = {128, 128, 128, 64,  64,  64,  64, 32,
                                                 255, 255, 255, 255,   0,   0,   0, 128};

static const std::vector<uint8_t> REF_3C = {255,   0,   0,  // red
                                              0,   0, 255,  // blue
                                            255, 255, 255,  // white
                                              0, 255,   0}; // green

static const std::vector<uint8_t> REF_3C_JPG = {254,   0,   0,  // red
                                                  0,   0, 254,  // blue
                                                255, 255, 255,  // white
                                                  1, 255,   1}; // green

static const std::vector<uint8_t> REF_3C_LONG = {127, 63, 191, 127, 63, 191, 127, 63, 191, 127, 63, 191};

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
  _LoadImage("4c.png", REF_3C, 3);
  _LoadImage("2c.png", REF_2C, 2);
  _LoadImage("1c.png", REF_1C, 1);
}

TEST_CASE("Load.Tiff")
{
  _LoadImage("4c.tiff", REF_3C, 3);
  _LoadImage("2c.tiff", REF_2C, 2);
  _LoadImage("1c.tiff", REF_1C, 1);
}

TEST_CASE("Load.Exr")
{
  _LoadImage("4c.exr", REF_3C, 3);
}

TEST_CASE("Load.Hdr")
{
  _LoadImage("4c.hdr", REF_3C, 3);
}

TEST_CASE("Load.Jpg")
{
  _LoadImage("4c.jpg", REF_3C_JPG, 3);
  _LoadImage("1c.jpg", REF_1C, 1);
}

TEST_CASE("Load.Tga")
{
  _LoadImage("4c.tga", REF_3C, 3);
  _LoadImage("2c.tga", REF_2C, 2);
  _LoadImage("1c.tga", REF_1C, 1);
}

TEST_CASE("Load.Dds")
{
  _LoadImage("4c.dds", REF_3C_ALPHA, 4);

  ImgioImage bc1 = _LoadImageInfo("4c_bc1.dds");
  CHECK_EQ(bc1.format, ImgioFormat::Bc1Unorm);
  CHECK_EQ(bc1.colorSpace, ImgioColorSpace::Default);
  CHECK_EQ(bc1.width, 5u);
  CHECK_EQ(bc1.height, 5u);
  CHECK_EQ(bc1.channelCount, 4u);
  CHECK_EQ(bc1.data, REF_BC1);

  ImgioImage bc7 = _LoadImageInfo("4c_bc7_srgb.dds");
  CHECK_EQ(bc7.format, ImgioFormat::Bc7UnormSrgb);
  CHECK_EQ(bc7.colorSpace, ImgioColorSpace::Srgb);
  CHECK_EQ(bc7.width, 4u);
  CHECK_EQ(bc7.height, 4u);
  CHECK_EQ(bc7.channelCount, 4u);
  CHECK_EQ(bc7.data, REF_BC7);

  ImgioImage r32f = _LoadImageInfo("1c_r32f.dds");
  CHECK_EQ(r32f.format, ImgioFormat::R32Float);
  CHECK_EQ(r32f.colorSpace, ImgioColorSpace::Default);
  CHECK_EQ(r32f.width, 2u);
  CHECK_EQ(r32f.height, 1u);
  CHECK_EQ(r32f.channelCount, 1u);
  CHECK_EQ(r32f.data, REF_R32F);
}

TEST_CASE("Load.GreyscaleChannelToRgb")
{
  _LoadImage("1c.png", REF_1C_RGB, 3, ImgioLoadFlags::GreyscaleChannelToRgb);
  _LoadImage("2c.png", REF_2C_RGBA, 4, ImgioLoadFlags::GreyscaleChannelToRgb);
  _LoadImage("1c.jpg", REF_1C_RGB, 3, ImgioLoadFlags::GreyscaleChannelToRgb);
  _LoadImage("1c.tga", REF_1C_RGB, 3, ImgioLoadFlags::GreyscaleChannelToRgb);
  _LoadImage("2c.tga", REF_2C_RGBA, 4, ImgioLoadFlags::GreyscaleChannelToRgb);
  _LoadImage("1c.tiff", REF_1C_RGB, 3, ImgioLoadFlags::GreyscaleChannelToRgb);
  _LoadImage("2c.tiff", REF_2C_RGBA, 4, ImgioLoadFlags::GreyscaleChannelToRgb);
}

TEST_CASE("Load.ColorSpace")
{
  CHECK_EQ(_LoadImageColorSpace("4c.png"), ImgioColorSpace::Default);
  CHECK_EQ(_LoadImageColorSpace("srgb.png"), ImgioColorSpace::Srgb);
  CHECK_EQ(_LoadImageColorSpace("gamma_linear.png"), ImgioColorSpace::Linear);
  CHECK_EQ(_LoadImageColorSpace("4c.tiff"), ImgioColorSpace::Default);
  CHECK_EQ(_LoadImageColorSpace("4c.exr"), ImgioColorSpace::Linear);
  CHECK_EQ(_LoadImageColorSpace("4c.hdr"), ImgioColorSpace::Linear);
  CHECK_EQ(_LoadImageColorSpace("4c.jpg"), ImgioColorSpace::Default);
  CHECK_EQ(_LoadImageColorSpace("4c.tga"), ImgioColorSpace::Default);
}

// Channels are assigned to the output in canonical channel order (layer, well-known suffix
// priority, name), matching OIIO and thus Houdini (Karma). Only the channels present in the
// file are kept. With the 'greyscale to RGB' option, OIIO's gray_to_rgb behavior is applied: a
// lone channel is replicated to RGB, and a two-channel greyscale+alpha image becomes RRRA.
TEST_CASE("Load.ExrChannelMapping")
{
  struct ExrChannelTest
  {
    const char* fileName;
    std::vector<uint8_t> ref;
    std::vector<uint8_t> refGreyscale;
  };

  const ExrChannelTest cases[] = {
    // R
    { "1c_r_range.exr",
      {  0, 255, 255, 63 },
      {  0,   0,   0, 255, 255, 255, 255, 255, 255, 63,  63,  63 } },
    // Y (no special meaning; first channel)
    { "1c_y.exr",
      {127, 63, 0, 255 },
      {127, 127, 127,  63,  63,  63,   0,   0,   0, 255, 255, 255 } },
    // A (no special meaning; first channel)
    { "1c_a.exr",
      {127, 63, 0, 255 },
      {127, 127, 127,  63,  63,  63,   0,   0,   0, 255, 255, 255 } },
    // R G
    { "2c_rg.exr",
      {191, 63, 191, 63, 191, 63, 191, 63 },
      {191, 63, 191, 63, 191, 63, 191, 63 } },
    // Z NX (canonical order: Z, NX)
    { "2c_z_nx.exr",
      {191, 63, 191, 63, 191, 63, 191, 63 },
      {191, 63, 191, 63, 191, 63, 191, 63 } },
    // RY BY (canonical order: BY, RY)
    { "2c_ry_by.exr",
      {63, 191, 63, 191, 63, 191, 63, 191 },
      {63, 191, 63, 191, 63, 191, 63, 191 } },
    // Y A (greyscale + alpha: promoted to RRRA by the option, like OIIO)
    { "2c_y_a.exr",
      {191, 63, 191, 63, 191, 63, 191, 63 },
      {191, 191, 191, 63, 191, 191, 191, 63, 191, 191, 191, 63, 191, 191, 191, 63 } },
    // diffuse.R (layer prefix)
    { "1c_layer.exr",
      {127, 63, 0, 255 },
      {127, 127, 127,  63,  63,  63,   0,   0,   0, 255, 255, 255 } },
    // X Y Z (normal-map layer: X/Y/Z order instead of the default Y/Z/X)
    { "3c_xyz.exr",
      {191, 127, 63, 191, 127, 63, 191, 127, 63, 191, 127, 63 },
      {191, 127, 63, 191, 127, 63, 191, 127, 63, 191, 127, 63 } },
  };

  for (const ExrChannelTest& testCase : cases)
  {
    CAPTURE(testCase.fileName);
    uint32_t channelCount = (uint32_t) (testCase.ref.size() / 4);
    uint32_t greyscaleChannelCount = (uint32_t) (testCase.refGreyscale.size() / 4);

    _LoadImage(testCase.fileName, testCase.ref, channelCount);
    _LoadImage(testCase.fileName, testCase.refGreyscale, greyscaleChannelCount,
               ImgioLoadFlags::GreyscaleChannelToRgb);
  }
}

TEST_CASE("LoadHdr.Exr")
{
  _LoadImageHdr("4c.exr", { half(1.0f), half(0.0f), half(0.0f),    // red
                            half(0.0f), half(0.0f), half(1.0f),    // blue
                            half(1.0f), half(1.0f), half(1.0f),    // white
                            half(0.0f), half(1.0f), half(0.0f) },  // green
                  3);
}

TEST_CASE("Load.ExrLongChannelNames")
{
  _LoadImage("3c_long.exr", REF_3C_LONG, 3);
}

TEST_CASE("LoadHdr.ExrChannelMapping")
{
  // 1c_a: 0.5, 0.25, 0, 1 in output order.
  _LoadImageHdr("1c_a.exr", { half(0.5f), half(0.25f), half(0.0f), half(1.0f) }, 1);

  _LoadImageHdr("1c_a.exr", { half(0.5f),  half(0.5f),  half(0.5f),
                              half(0.25f), half(0.25f), half(0.25f),
                              half(0.0f),  half(0.0f),  half(0.0f),
                              half(1.0f),  half(1.0f),  half(1.0f) },
                3, ImgioLoadFlags::GreyscaleChannelToRgb);

  // 2c_z_nx: Z=0.75, NX=0.25.
  _LoadImageHdr("2c_z_nx.exr", { half(0.75f), half(0.25f),
                                 half(0.75f), half(0.25f),
                                 half(0.75f), half(0.25f),
                                 half(0.75f), half(0.25f) },
                2);
}
