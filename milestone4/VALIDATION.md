# Validation record

Validated 2 November 2026.

- All three notebook schemas and Python code cells validate/compile.
- H1 notebook executed end-to-end on the supplied saved probabilities; all five folds and 15 backbones verified for index alignment and 30 completed epochs. Primary and exploratory groups are explicit. Weight normalization sums to one per fold.
- H2 setup and architecture diagram cells executed; `RUN_H2=False` leaves real training pending. All three architectures passed classifier-head trainability checks, increasing trainable counts at 0/25/50/100% module fractions, and complete all-layer training at 100%.
- At partial depth, gradient/optimizer steps changed the head but left frozen parameters bitwise unchanged. Frozen BatchNorm modules stayed in evaluation mode. A separate synthetic ResNet-18 frozen-backbone fit exercised the actual new fit loop and checkpoint reload with matching probability outputs. Synthetic checks are functional tests, not chest-X-ray metrics.
- TTA identity is exactly the unchanged tensor before normalization; all five deterministic geometric views preserve tensor shape and finite values.
- H3 ran real inference over all 5,856 outer-test images, all three trained backbones, all five folds and five views, using the available MPS GPU. No new training occurred. Identity controls, saved weights, five-view probability means, output coverage and model-order/fold alignment were checked. The H3 notebook then executed end-to-end to display cached measured results.
- The full H2 depth training grid has not been run. Kaggle CUDA execution of the new H2/H3 programs has not been performed here. H3 local MPS timing is not a Kaggle GPU runtime estimate.
- Generated design, accuracy/cost, confusion-matrix, view-example and case-analysis figures were inspected for readable labels and layout.

No original baseline files were edited. Executed notebooks are self-contained for code; external baseline inputs still must be attached in Kaggle.
