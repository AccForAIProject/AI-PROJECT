# Annotation limits after the mapping fix

The category interpretation has been corrected using raw-ID/image review. See `Label_Mapping_Review.md` for the mapping, evidence and provenance.

The correction does not repair every original annotation. Mixed background (raw 1) includes grass, parking, construction and other surfaces. Those pixels are ignored during training. Some existing boundaries are coarse and some objects are omitted. Member 2 should review these annotations before the group presents complete green-space coverage.

The provided 1,392 / 304 / 304 split is preserved. No shared source-image filename groups or byte-identical images were found across splits, but geographic overlap and provenance were not independently assessed.

The model has five outputs even though some training targets are ignored. Its predictions over ignored regions have no supervised validation. Calculating a percentage from all predicted pixels is possible, but it does not make that percentage a validated coverage estimate.

The earlier incorrect run was archived outside the active deliverable package. Use only `runs/corrected_initial/best_model.pt` with its recorded mapping and class order.
