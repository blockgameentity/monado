# vrbench: OpenXR + Vulkan test client that behaves like a VR game (see main.cpp).
# nix-build -E 'with import <nixpkgs> {}; callPackage ./default.nix {}'
{
  stdenv,
  lib,
  glslang,
  openxr-loader,
  vulkan-headers,
  vulkan-loader,
}:
stdenv.mkDerivation {
  pname = "vrbench";
  version = "0.1";
  src = lib.fileset.toSource {
    root = ./.;
    fileset = lib.fileset.unions [
      ./main.cpp
      ./shader.vert
      ./shader.frag
    ];
  };
  nativeBuildInputs = [ glslang ];
  buildInputs = [
    openxr-loader
    vulkan-headers
    vulkan-loader
  ];
  buildPhase = ''
    runHook preBuild
    glslangValidator -V --vn shader_vert -o shader_vert.h shader.vert
    glslangValidator -V --vn shader_frag -o shader_frag.h shader.frag
    $CXX -O2 -std=c++17 -Wall -o vrbench main.cpp -lopenxr_loader -lvulkan -lpthread
    runHook postBuild
  '';
  installPhase = ''
    install -Dm755 vrbench $out/bin/vrbench
  '';
  meta.mainProgram = "vrbench";
}
