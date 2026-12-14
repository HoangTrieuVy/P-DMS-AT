#!/usr/bin/env bash
# Render every scene, join them into docs/videos/full_presentation.mp4 and make GIFs.
# Usage: bash visualizations/make_presentation.sh [-ql|-qm|-qh]   (default -qh)
set -euo pipefail
QUALITY="${1:--qh}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MEDIA="${MEDIA_DIR:-$ROOT/media}"
OUT="$ROOT/docs/videos"
cd "$ROOT"

ORDER=(
  presentation:TitleCard presentation:SectionIntro presentation:IntroProblem
  presentation:SectionSota presentation:SotaTwoStep presentation:SotaMumfordShah
  presentation:Contributions presentation:SectionModel
  dms_scenes:ModelIntro dms_scenes:EdgeGrid
  at_discretization:ATCellComplex at_discretization:ATIncidenceD0 at_discretization:ATCurlD1
  at_discretization:ATPenalty presentation:SectionAlgo
  at_discretization:ATProximal at_discretization:ATAlgorithms dms_scenes:Iterations
  presentation:SectionExp dms_scenes:SchemeComparison at_discretization:ATEpsDescent
  at_discretization:ATGoldenGrid at_discretization:ATResults presentation:Conclusion
)
case "$QUALITY" in -ql) RES=480p15 ;; -qm) RES=720p30 ;; *) RES=1080p60 ;; esac

LIST="$MEDIA/presentation_list.txt"
: > "$LIST"
for item in "${ORDER[@]}"; do
  file="${item%%:*}"; scene="${item##*:}"
  video="$MEDIA/videos/$file/$RES/$scene.mp4"
  if [ ! -f "$video" ] || [ -n "${FORCE:-}" ]; then
    manim "$QUALITY" --media_dir "$MEDIA" --disable_caching "visualizations/$file.py" "$scene"
  fi
  echo "file '$video'" >> "$LIST"
done
mkdir -p "$OUT"
ffmpeg -v error -y -f concat -safe 0 -i "$LIST" -c copy "$OUT/full_presentation.mp4"
echo "wrote $OUT/full_presentation.mp4"

# GIFs: 640 px wide, 12 fps, palette per clip
mkdir -p "$ROOT/docs/gifs"
gif() {  # file scene start duration
  local src="$MEDIA/videos/$1/$RES/$2.mp4" dst="$ROOT/docs/gifs/$2.gif"
  ffmpeg -v error -y -ss "$3" -t "$4" -i "$src" \
    -vf "fps=12,scale=640:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=bayer:bayer_scale=4" \
    "$dst"
  echo "wrote $dst"
}
gif dms_scenes Iterations 1 13
gif at_discretization ATCellComplex 0 14
gif at_discretization ATCurlD1 2 14
gif at_discretization ATPenalty 3 11
gif at_discretization ATEpsDescent 2 13
gif at_discretization ATGoldenGrid 1 13
