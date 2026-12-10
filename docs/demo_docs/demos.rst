Demos
=====

The demos show how to integrate ACCV-Lab packages into training and inference workflows and measure
their performance. Evaluation results are also linked from the corresponding package documentation.

The :doc:`StreamPETR-based demos <streampetr/index>` show how to accelerate training with
:doc:`Batching Helpers <../contained_package_docs_mirror/batching_helpers/docs/index>` and the
:doc:`DALI Pipeline Framework <../contained_package_docs_mirror/dali_pipeline_framework/docs/index>`,
and measure and profile performance with
:doc:`Optimization Testing Tools <../contained_package_docs_mirror/optim_test_tools/docs/index>`.
The documentation includes integration tutorials, setup instructions and evaluation results.

The :doc:`auto-labeling demo <auto_labeling/index>` uses StreamPETR to generate initial annotations from
calibrated multi-camera videos, showcasing GPU decoding and prefetching with the
:doc:`On-Demand Video Decoder <../contained_package_docs_mirror/on_demand_video_decoder/docs/index>`.
It includes inference, visualization and performance comparisons.

.. toctree::
   :hidden:
   :maxdepth: 2

   streampetr/index
   auto_labeling/index
