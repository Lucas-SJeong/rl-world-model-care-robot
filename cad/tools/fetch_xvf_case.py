"""XVF3800 케이스(Seeed 공식 3D 파일)를 받아 STL로 바꾼다. 18 마이크 케이스 아랫판이 이 STL을 쓴다.

Seeed 파일은 저장소에 넣지 않는다 (cad/vendor/는 .gitignore). 처음 한 번 이 스크립트를 돌린다.
  pip install gmsh
  python cad/tools/fetch_xvf_case.py
받는 파일 (Seeed 제품 페이지 "reSpeaker XVF3800 3D-Enclosure-Up/Down File"):
  https://files.seeedstudio.com/wiki/respeaker_xvf3800_usb/3d/1-up.stp    (위 케이스, 원본 그대로 씀. 보기용)
  https://files.seeedstudio.com/wiki/respeaker_xvf3800_usb/3d/1-down.stp  (아랫판, 18에서 케이블 구멍을 냄)
STEP 좌표 그대로 둔다: x = 보드 x, y = 위(LED 면), z = 보드 −y (포트 쪽 +z). 단위 mm.
"""
import os
import sys
import urllib.request

import gmsh

BASE = "https://files.seeedstudio.com/wiki/respeaker_xvf3800_usb/3d/"
HERE = os.path.dirname(os.path.abspath(__file__))
VENDOR = os.path.join(HERE, "..", "vendor")


def fetch(name):
    path = os.path.join(VENDOR, name)
    if not os.path.exists(path):
        print("받는 중", name)
        urllib.request.urlretrieve(BASE + name, path)
    return path


def to_stl(step, stl, size_max=3.0):
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("m")
    gmsh.model.occ.importShapes(step)
    gmsh.model.occ.synchronize()
    print(os.path.basename(step), "bbox", [round(v, 2) for v in gmsh.model.getBoundingBox(-1, -1)])
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 12)
    gmsh.option.setNumber("Mesh.MeshSizeMax", size_max)
    gmsh.option.setNumber("Mesh.Binary", 1)
    gmsh.model.mesh.generate(2)
    gmsh.write(stl)
    gmsh.finalize()


def main():
    os.makedirs(VENDOR, exist_ok=True)
    for part in ["1-down", "1-up"]:
        step = fetch(part + ".stp")
        stl = os.path.join(VENDOR, "xvf3800_case_" + part[2:] + ".stl")
        to_stl(step, stl)
        print("->", os.path.normpath(stl), os.path.getsize(stl) // 1024, "KB")


if __name__ == "__main__":
    sys.exit(main())
