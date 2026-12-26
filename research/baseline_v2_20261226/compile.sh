set -e
mkdir -p scratch
gcc -O3 -fPIC -shared -I$(python -c "import sysconfig;print(sysconfig.get_paths()['include'])") src/lev.c -o distance.so
gcc -O3 -fPIC -shared branch/pair.c -o scratch/pair.so
