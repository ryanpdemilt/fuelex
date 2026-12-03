
export GEO_FILE="/home/rdemilt/redsky/fuelex/data/geo/RDS-2020-0020/Data/Pyromes_CONUS_20200206.shp"
export OUT_FILE="./data/"

mkdir -p $OUT_FILE

uv run fuelex sample \
     --geometry $GEO_FILE \
     --group_names PYROME \
     --groups 4 26 27 45\
     --img_size 224 \
     --seed 2000 \
     --outfile $OUT_FILE \
     --dataset landfire \
     --splits test val train \
     --split-sizes 0.2 0.1 0.7 \
     --expname fuelex-pyromes \