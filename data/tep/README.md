# Tennessee Eastman process data (third phase)

The Braatz Tennessee Eastman data set is used:
- d00.dat and d00_te.dat (normal operation);
- d01.dat to d21.dat and d01_te.dat to d21_te.dat (process faults IDV 1-21).

Reference: Chiang, Russell & Braatz, *Fault Detection and Diagnosis in Industrial Systems*, Springer (2001). The data is
distributed under the University of Illinois permission notice in `LICENSE_Braatz.txt`.

The data files are not redistributed here. To download them, from the repository root:

```
base=https://raw.githubusercontent.com/camaramm/tennessee-eastman-profBraatz/master
for i in $(seq -w 0 21); do for s in "" "_te"; do curl -sfL -o data/tep/d${i}${s}.dat $base/d${i}${s}.dat; done; done
```

There are 44 files, about 26 MB in total. The location can be changed with the environment variable `TEP_DIR`.
