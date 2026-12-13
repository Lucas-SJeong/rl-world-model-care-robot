#!/usr/bin/env bash
# 모든 부품을 stl/ 폴더로 내보낸다. 사용: bash cad/export.sh  (Windows는 Git Bash)
# 위험 부품을 여유 두 벌로 뽑을 때: CLEARS="0.3 0.5" bash cad/export.sh
set -euo pipefail
cd "$(dirname "$0")"
OPENSCAD="${OPENSCAD:-openscad}"
command -v "$OPENSCAD" >/dev/null 2>&1 || OPENSCAD="/c/Program Files/OpenSCAD/openscad.com"
mkdir -p stl
for f in $(ls parts/*.scad test/*.scad | grep -v 12_head_sheet); do   # 12는 2D 전개도라 아래에서 DXF로
  name="$(basename "$f" .scad)"
  if [ "$name" = 18_mic_case ] && [ ! -f vendor/xvf3800_case_down.stl ]; then echo "== 18 건너뜀: python cad/tools/fetch_xvf_case.py 먼저"; continue; fi
  for c in ${CLEARS:-0.3}; do
    suffix=""; [ -n "${CLEARS:-}" ] && suffix="_c${c/./}"
    echo "== $name$suffix"
    "$OPENSCAD" -q -D "fit_clear=$c" -o "stl/${name}${suffix}.stl" "$f"
  done
done
# 시트 전개도 (2D): 칼로 자를 때 1:1로 출력하거나 레이저 업체에 보냄
"$OPENSCAD" -q -D 'part="sheet"' -o stl/11_body_sheet_flat.dxf parts/11_body_sheet.scad
"$OPENSCAD" -q -D 'part="sheet"' -o stl/11_body_sheet_flat.svg parts/11_body_sheet.scad
"$OPENSCAD" -q -o stl/12_head_sheet_flat.dxf parts/12_head_sheet.scad
"$OPENSCAD" -q -o stl/12_head_sheet_flat.svg parts/12_head_sheet.scad
