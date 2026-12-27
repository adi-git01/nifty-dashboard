cd /tmp/valstudy/exitpe; set -e
until grep -q "^DONE" data/files.log; do sleep 3; done
python build_q.py > data/build_q.log 2>&1; python build_vel.py > data/build_vel.log 2>&1; python build_sector.py > data/build_sector.log 2>&1; python join_states.py > data/join.log 2>&1; touch train/READY_VEL
until [ -f ../valbt2/data/ALLDONE ]; do sleep 3; done
python build_engine.py > data/build_engine.log 2>&1; python build_sector.py > data/build_sector.log 2>&1; python join_states.py > data/join.log 2>&1
sha256sum train/*.parquet LOCKED/*.parquet > data/final_panels.sha; touch train/READY; date
