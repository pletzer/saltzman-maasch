#!/bin/sh
# Fetch the public data used by the fits into data/ (see REPORT.md section 3).
mkdir -p data && cd data
curl -sL -o lr04.txt https://lorraine-lisiecki.com/LR04stack.txt
curl -sL -o insol_la2004.txt https://www.ncei.noaa.gov/pub/data/paleo/climate_forcing/orbital_variations/insolation/orbit91
curl -sL -o edc_co2.txt https://www.ncei.noaa.gov/pub/data/paleo/icecore/antarctica/epica_domec/edc-co2-2008.txt
