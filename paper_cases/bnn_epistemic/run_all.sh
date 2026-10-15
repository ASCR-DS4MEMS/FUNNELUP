set -e
for step in 1.data 2.embed_analytical 3.train 4.metrics; do
    cd $step
    bash run.sh
    cd ..
done
