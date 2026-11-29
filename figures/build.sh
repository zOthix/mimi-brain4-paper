#!/bin/bash
# Build the method figures: PDF with tectonic, PNG at 200 dpi with pdftoppm. Usage: bash build.sh [fig_name ...]
cd "$(dirname "$0")"
for f in ${@:-fig_arch fig_pathways fig_memory fig_protocol}; do
  f=${f%.tex}
  tectonic -c minimal "$f.tex" >/dev/null 2>"$f.log" || { grep -v -i fontconfig "$f.log" | tail -15; exit 1; }
  pdftoppm -png -r 200 -singlefile "$f.pdf" "$f"
  rm -f "$f.log"
  echo "$f: $(pdfinfo "$f.pdf" | awk '/Page size/{printf "%.0f x %.0f mm", $3*25.4/72, $5*25.4/72}')"
done
