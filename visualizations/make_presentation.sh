#!/usr/bin/env bash
# Render every scene, join them into docs/presentation.mp4 and make the README GIFs.
# Usage: bash visualizations/make_presentation.sh [-ql|-qm|-qh]   (default -qh)
set -euo pipefail
QUALITY="${1:--qh}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MEDIA="${MEDIA_DIR:-$ROOT/media}"
OUT="$ROOT/docs"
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
ffmpeg -v error -y -f concat -safe 0 -i "$LIST" -c copy "$OUT/presentation.mp4"
echo "wrote $OUT/presentation.mp4"

# GIFs for the README: 640 px wide, 10 fps, one palette per clip, optional speed-up
mkdir -p "$ROOT/docs/gifs"
gif() {  # name file scene start duration speed
  local src="$MEDIA/videos/$2/$RES/$3.mp4" dst="$ROOT/docs/gifs/$1.gif"
  ffmpeg -v error -y -ss "$4" -t "$5" -i "$src" \
    -vf "setpts=PTS/$6,fps=10,scale=640:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=bayer:bayer_scale=5" \
    "$dst"
  echo "wrote $dst"
}
gif 01_problem        presentation      IntroProblem 0.5 12.5 1.3
gif 02_model          dms_scenes        ModelIntro   0.5 9.0  1.2
gif 03_edges          dms_scenes        EdgeGrid     1.0 15.5 1.5
gif 04_curl           at_discretization ATCurlD1     1.0 22.0 1.6
gif 05_at_penalty     at_discretization ATPenalty    1.0 11.8 1.3
gif 06_algorithm      dms_scenes        Iterations   1.0 16.3 1.3
gif 07_eps_descent    at_discretization ATEpsDescent 1.0 15.2 1.3
gif 08_results        at_discretization ATResults    0.5 11.0 1.2
