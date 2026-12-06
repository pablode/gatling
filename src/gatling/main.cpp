//
// Copyright (C) 2019-2022 Pablo Delgado Krämer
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

#include <pxr/pxr.h>
#include <pxr/base/gf/gamma.h>
#include <pxr/base/tf/stopwatch.h>
#include <pxr/imaging/hd/camera.h>
#include <pxr/imaging/hd/engine.h>
#include <pxr/imaging/hd/rendererPluginRegistry.h>
#include <pxr/imaging/hd/pluginRenderDelegateUniqueHandle.h>
#include <pxr/imaging/hd/renderDelegate.h>
#include <pxr/imaging/hd/rendererPlugin.h>
#include <pxr/imaging/hd/renderPass.h>
#include <pxr/imaging/hd/renderPassState.h>
#include <pxr/imaging/hd/renderBuffer.h>
#include <pxr/imaging/hd/renderIndex.h>
#include <pxr/imaging/hd/tokens.h>
#include <pxr/imaging/hf/pluginDesc.h>
#include <pxr/imaging/hgi/hgi.h>
#include <pxr/imaging/hgi/tokens.h>
#include <pxr/imaging/hio/image.h>
#include <pxr/imaging/hio/imageRegistry.h>
#include <pxr/imaging/hio/types.h>
#include <pxr/usd/ar/resolver.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdGeom/camera.h>
#include <pxr/usd/usdGeom/primvarsAPI.h>
#include <pxr/usd/usdShade/material.h>
#include <pxr/usdImaging/usdImaging/delegate.h>
#include <pxr/usdImaging/usdImaging/primvarUtils.h>

#include <algorithm>
#include <memory>

#include "Argparse.h"
#include "SimpleRenderTask.h"

PXR_NAMESPACE_USING_DIRECTIVE

TF_DEFINE_PRIVATE_TOKENS(
  _AppTokens,
  (HdGatlingRendererPlugin)
);

namespace
{
  // Legacy UsdImagingDelegate does not expose primvars authored on material prims.
  class _SceneDelegate final : public UsdImagingDelegate
  {
  public:
    _SceneDelegate(HdRenderIndex* renderIndex, const UsdStageRefPtr& stage)
      : UsdImagingDelegate(renderIndex, SdfPath::AbsoluteRootPath())
      , _stage(stage)
    {
    }

    HdPrimvarDescriptorVector GetPrimvarDescriptors(const SdfPath& id, HdInterpolation interpolation) override
    {
      HdPrimvarDescriptorVector descriptors = UsdImagingDelegate::GetPrimvarDescriptors(id, interpolation);

      UsdPrim prim = _stage->GetPrimAtPath(id);
      if (!prim || !prim.IsA<UsdShadeMaterial>())
      {
        return descriptors;
      }

      for (const UsdGeomPrimvar& primvar : UsdGeomPrimvarsAPI(prim).GetAuthoredPrimvars())
      {
        HdInterpolation primvarInterpolation = UsdImagingUsdToHdInterpolation(primvar.GetInterpolation());
        if (primvarInterpolation == interpolation)
        {
          descriptors.emplace_back(primvar.GetPrimvarName(), primvarInterpolation);
        }
      }

      return descriptors;
    }

  private:
    UsdStageRefPtr _stage;
  };

  HdCamera* _FindCamera(UsdStageRefPtr& stage, HdRenderIndex* renderIndex, std::string& settingsCameraPath)
  {
    SdfPath cameraPath;

    if (!settingsCameraPath.empty())
    {
      cameraPath = SdfPath(settingsCameraPath);
    }
    else
    {
      UsdPrimRange primRange = stage->TraverseAll();
      for (auto prim = primRange.cbegin(); prim != primRange.cend(); prim++)
      {
        if (!prim->IsA<UsdGeomCamera>())
        {
          continue;
        }
        cameraPath = prim->GetPath();
        break;
      }
    }

    HdCamera* camera = static_cast<HdCamera*>(renderIndex->GetSprim(HdTokens->camera, cameraPath));

    return camera;
  }

  float _AccurateLinearToSrgb(float linearValue)
  {
    // Moving Frostbite to Physically Based Rendering 3.0, Section 5.1.5:
    // https://seblagarde.files.wordpress.com/2015/07/course_notes_moving_frostbite_to_pbr_v32.pdf
    float sRgbLo = linearValue * 12.92f;
    float sRgbHi = (std::pow(std::abs(linearValue), 1.0f / 2.4f) * 1.055f) - 0.055f;
    return (linearValue <= 0.0031308f) ? sRgbLo : sRgbHi;
  }
}

int main(int argc, const char* argv[])
{
  // Init plugin.
  HdRendererPluginRegistry& pluginRegistry = HdRendererPluginRegistry::GetInstance();
  HdRendererPluginHandle plugin = pluginRegistry.GetOrCreateRendererPlugin(_AppTokens->HdGatlingRendererPlugin);

  if (!plugin)
  {
    fprintf(stderr, "HdGatling plugin not found\n");
    return EXIT_FAILURE;
  }

#if PXR_VERSION >= 2608
  if (!plugin->IsSupported(HdRendererCreateArgsSchema(nullptr)))
#elif PXR_VERSION >= 2511
  if (!plugin->IsSupported(HdRendererCreateArgs()))
#else
  if (!plugin->IsSupported())
#endif
  {
    fprintf(stderr, "HdGatling plugin not supported\n");
    return EXIT_FAILURE;
  }

  HdRenderDelegate* renderDelegate = plugin->CreateRenderDelegate();
  TF_AXIOM(renderDelegate);

  renderDelegate->SetRenderSetting(HdRenderSettingsTokens->enableInteractive, VtValue(false));

  // Handle cmdline args.
  AppSettings settings;
  if (!ParseArgs(argc, argv, *renderDelegate, settings))
  {
    return EXIT_FAILURE;
  }
  if (settings.help)
  {
    return EXIT_SUCCESS;
  }

  // Load scene.
  TfStopwatch loadTimer;
  loadTimer.Start();

  UsdStageRefPtr stage = UsdStage::Open(settings.sceneFilePath);

  loadTimer.Stop();

  if (!stage)
  {
    fprintf(stderr, "Unable to open USD stage file\n");
    return EXIT_FAILURE;
  }

  printf("USD scene loaded (%.3fs)\n", loadTimer.GetSeconds());
  fflush(stdout);

  std::unique_ptr<HdRenderIndex> renderIndex(HdRenderIndex::New(renderDelegate, HdDriverVector()));
  TF_AXIOM(renderIndex.get());

  std::unique_ptr<UsdImagingDelegate> sceneDelegate = std::make_unique<_SceneDelegate>(renderIndex.get(), stage);
  sceneDelegate->Populate(stage->GetPseudoRoot());
  sceneDelegate->SetTime(0);
  sceneDelegate->SetRefineLevelFallback(4);

  HdCamera* camera = _FindCamera(stage, renderIndex.get(), settings.cameraPath);
  if (!camera)
  {
    fprintf(stderr, "Camera not found\n");
    return EXIT_FAILURE;
  }

  // Set up rendering context.
  const TfToken aovName(settings.aov);
  const HdAovDescriptor aovDesc = renderDelegate->GetDefaultAovDescriptor(aovName);
  HdRenderBuffer* renderBuffer = (HdRenderBuffer*)renderDelegate->CreateFallbackBprim(HdPrimTypeTokens->renderBuffer);
  renderBuffer->Allocate(GfVec3i(settings.imageWidth, settings.imageHeight, 1), aovDesc.format, aovDesc.multiSampled);

  HdRenderPassAovBindingVector aovBindings(1);
  aovBindings[0].aovName = aovName;
  aovBindings[0].renderBuffer = renderBuffer;

  CameraUtilFraming framing;
  framing.dataWindow = GfRect2i(GfVec2i(0, 0), GfVec2i(settings.imageWidth, settings.imageHeight));
  framing.displayWindow = GfRange2f(GfVec2f(0.0f, 0.0f), GfVec2f((float) settings.imageWidth, (float) settings.imageHeight));
  framing.pixelAspectRatio = 1.0f;

  auto renderPassState = std::make_shared<HdRenderPassState>();

#if PXR_VERSION <= 2311
  std::pair<bool, CameraUtilConformWindowPolicy> overrideWindowPolicy(false, CameraUtilFit);
  renderPassState->SetCameraAndFraming(camera, framing, overrideWindowPolicy);
#else
  std::optional<CameraUtilConformWindowPolicy> overrideWindowPolicy(CameraUtilFit);
  renderPassState->SetCamera(camera);
  renderPassState->SetFraming(framing);
  renderPassState->SetOverrideWindowPolicy(overrideWindowPolicy);
#endif

  renderPassState->SetAovBindings(aovBindings);

  HdRprimCollection renderCollection(HdTokens->geometry, HdReprSelector(HdReprTokens->refined));
  HdRenderPassSharedPtr renderPass = renderDelegate->CreateRenderPass(renderIndex.get(), renderCollection);

  TfTokenVector renderTags{ HdRenderTagTokens->geometry, HdRenderTagTokens->render };
  auto renderTask = std::make_shared<SimpleRenderTask>(renderPass, renderPassState, renderTags);

  HdTaskSharedPtrVector tasks;
  tasks.push_back(renderTask);

  // Perform rendering.
  TfStopwatch renderTimer;
  renderTimer.Start();

  HdEngine engine;
  engine.Execute(renderIndex.get(), &tasks);
  renderBuffer->Resolve();

  renderTimer.Stop();

  printf("Rendering finished (%.3fs)\n", renderTimer.GetSeconds());
  fflush(stdout);

  // Gamma correction.
  float* mappedMem = (float*) renderBuffer->Map();
  TF_AXIOM(mappedMem);

  HdFormat format = renderBuffer->GetFormat();
  int pixelCount = renderBuffer->GetWidth() * renderBuffer->GetHeight();

  if (settings.gammaCorrection)
  {
    if (aovName == HdAovTokens->color && format == HdFormatFloat32Vec4)
    {
      for (int i = 0; i < pixelCount; i++)
      {
        mappedMem[i * 4 + 0] = _AccurateLinearToSrgb(mappedMem[i * 4 + 0]);
        mappedMem[i * 4 + 1] = _AccurateLinearToSrgb(mappedMem[i * 4 + 1]);
        mappedMem[i * 4 + 2] = _AccurateLinearToSrgb(mappedMem[i * 4 + 2]);
      }
    }
    else
    {
      printf("Warning: gamma correction not applicable\n");
      fflush(stdout);
    }
  }

  // Image writer doesn't support all render buffer formats, so convert formats appropriately.
  HioFormat storageFormat = HioFormat::HioFormatFloat32Vec4;
  std::vector<float> idMem;
  const void* imageMem = mappedMem;

  if (format == HdFormatFloat32)
  {
    storageFormat = HioFormat::HioFormatFloat32;
  }
  else if (format == HdFormatInt32)
  {
    const int* intMem = (const int*) mappedMem;
    idMem.resize(size_t(pixelCount) * 4);

    for (int i = 0; i < pixelCount; i++)
    {
      int value = intMem[i];
      idMem[i * 4 + 0] = float((value >> 0) & 0xFF) / 255.0f;
      idMem[i * 4 + 1] = float((value >> 8) & 0xFF) / 255.0f;
      idMem[i * 4 + 2] = float((value >> 16) & 0xFF) / 255.0f;
      idMem[i * 4 + 3] = 1.0f;
    }

    imageMem = idMem.data();
  }

  // Write image to file.
  TfStopwatch writeTimer;
  writeTimer.Start();

  HioImageSharedPtr image = HioImage::OpenForWriting(settings.outputFilePath);

  if (!image)
  {
    fprintf(stderr, "Unable to open output file for writing\n");
    return EXIT_FAILURE;
  }

  HioImage::StorageSpec storage;
  storage.width = (int) renderBuffer->GetWidth();
  storage.height = (int) renderBuffer->GetHeight();
  storage.depth = (int) renderBuffer->GetDepth();
  storage.format = storageFormat;
  storage.flipped = true;
  storage.data = (void*) imageMem;

  VtDictionary metadata;
  image->Write(storage, metadata);

  writeTimer.Stop();
  printf("Wrote image (%.3fs)\n", writeTimer.GetSeconds());
  fflush(stdout);

  renderBuffer->Unmap();
  HdRenderParam* renderParam = renderDelegate->GetRenderParam();
  renderBuffer->Finalize(renderParam);
  renderDelegate->DestroyBprim(renderBuffer);

  tasks.clear();
  renderTask.reset();
  renderPass.reset();
  sceneDelegate.reset();
  stage.Reset();
  renderIndex.reset();
  plugin->DeleteRenderDelegate(renderDelegate);

  return EXIT_SUCCESS;
}
