#!/usr/bin/env bash
# download_data.sh -- fetch the published DNS statistics used in Sec. VI of the paper
# and check them against the versions used there (checksums.sha256).
#
#   bash data/download_data.sh
#
# Files go into data/dns/ (Lee & Moser channel and Couette flow) and data/duct/
# (Vinuesa et al. rectangular ducts).  They are not redistributed in this
# repository; please cite the original publications when you use them:
#
#   Channel: M. Lee and R. D. Moser, J. Fluid Mech. 774, 395 (2015),
#            https://turbulence.oden.utexas.edu/channel2015/
#   Couette: M. Lee and R. D. Moser, J. Fluid Mech. 842, 128 (2018),
#            https://lee.me.uh.edu/?p=142
#   Ducts:   R. Vinuesa et al., J. Turbul. 15, 677 (2014);
#            R. Vinuesa, P. Schlatter and H. M. Nagib, Phys. Rev. Fluids 3, 054606 (2018),
#            https://www.mech.kth.se/~rvinuesa/DuctData/index.html
#
# The duct files are listed on the KTH page on an FTP server, which may not
# answer; the page also gives a newer SharePoint location (web browser only).
# If the FTP download fails, download from there, by hand, the files
#   AR_1_180/{zcoord,U,uu}_1_180.prof.txt     AR_1_360/{zcoord,U,uu}_1_360.prof.txt
#   AR_3_180/{zcoord,ycoord,U,uu}_3_180.prof.txt
#   AR_3_360/{zcoord,ycoord,U,uu}_3_360.prof.txt
# into data/duct/<folder>/, and run this script again to check them.
set -u
cd "$(dirname "$0")"

fetch() {   # fetch URL OUTFILE: download unless the file is already there
    local url="$1" out="$2"
    [ -s "$out" ] && return 0
    if command -v curl >/dev/null 2>&1; then
        curl -fsSL --retry 2 --connect-timeout 20 -o "$out" "$url" || { rm -f "$out"; return 1; }
    else
        wget -q -O "$out" "$url" || { rm -f "$out"; return 1; }
    fi
    [ -s "$out" ] || { rm -f "$out"; return 1; }
    echo "  ok    $out"
}

echo "== Channel (Lee & Moser 2015): mean profiles and Reynolds stresses"
mkdir -p dns
for R in 0180 0550 1000 2000 5200; do
    for kind in mean_prof vel_fluc_prof; do
        f="LM_Channel_${R}_${kind}"
        # primary site, then the mirror of the Lee group (same data, .txt name)
        fetch "https://turbulence.oden.utexas.edu/channel2015/data/${f}.dat" "dns/${f}.dat" \
          || fetch "https://lee.me.uh.edu/wp-content/uploads/2023/06/${f}.txt" "dns/${f}.dat" \
          || echo "  FAIL  dns/${f}.dat"
    done
done

echo "== Couette (Lee & Moser 2018): mean profiles and Reynolds stresses"
for R in R0093 R0220 R0500; do
    for kind in mean_prof vel_fluc_prof; do
        f="LM_Couette_${R}_100PI_${kind}.txt"
        fetch "https://lee.me.uh.edu/wp-content/uploads/2023/06/${f}" "dns/${f}" \
          || echo "  FAIL  dns/${f}  (see https://lee.me.uh.edu/?p=142)"
    done
done

echo "== Ducts (Vinuesa et al.): coordinates, mean streamwise velocity U, stress uu"
base="ftp://ftp.mech.kth.se/pub/rvinuesa/DuctData"
for case in "1 180" "1 360" "3 180" "3 360"; do
    set -- $case; AR=$1; RE=$2; dir="AR_${AR}_${RE}"
    mkdir -p "duct/${dir}"
    for q in zcoord ycoord U uu; do
        [ "$AR" = 1 ] && [ "$q" = ycoord ] && continue      # square duct: one coordinate file
        f="${q}_${AR}_${RE}.prof.txt"
        fetch "${base}/${dir}/${f}" "duct/${dir}/${f}" \
          || echo "  FAIL  duct/${dir}/${f}  (download it by hand, see the header of this script)"
    done
done

echo
echo "== Checking the files against the versions used in the paper"
if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -c checksums.sha256
else
    shasum -a 256 -c checksums.sha256
fi
echo "(A file reported as FAILED differs from the version used in the paper:"
echo " the data may have been updated, and the numbers may differ slightly.)"
