# Status of the two exploratory files

`objective_A.json` and `objective_B.json` were from processes started before the L2 loss setting was specified in the constructor. The probe writes file hashes at output time. The constructor and plan had been edited while those processes were still starting up, so the two exploratory files' hashes identify the subsequently edited files. Retain those two outputs for run history only.

`objective_A_l2.json` and `objective_B_l2.json` were launched in fresh interpreters after the edit. The explicitly selected L2 objective makes the constant-residual weight and gradient tests valid. The blind verdict, measurements table, and selection supplied for paired training use these two primary outputs.
