set -e
for step in 1.gen_features 2.data_split 3.train 4.metrics 5.propagation; do
    cd $step
    bash run.sh
    cd ..
done
