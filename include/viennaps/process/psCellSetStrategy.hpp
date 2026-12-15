#pragma once

#include "psProcessStrategy.hpp"

namespace viennaps {

/// The strategy of a model on cells, such as the cell set (VoxelPMCModel).
/// The model takes the domain and the process duration and carries out the
/// whole process itself in applyCellSet. It builds its cells from the domain's
/// level sets, runs them for the duration and writes the result into the
/// domain. The strategy is chosen for a model that sets isCellSet.
VIENNAPS_TEMPLATE_ND(NumericType, D)
class CellSetStrategy : public ProcessStrategy<NumericType, D> {
public:
  DEFINE_CLASS_NAME(CellSetStrategy)

  ProcessResult execute(ProcessContext<NumericType, D> &context) override {
    if (context.processDuration <= 0.) {
      VIENNACORE_LOG_ERROR("CellSetStrategy: the process duration must be "
                           "positive.");
      return ProcessResult::INVALID_INPUT;
    }
    context.model->applyCellSet(context.domain, context.processDuration);
    context.processTime = context.processDuration;
    return ProcessResult::SUCCESS;
  }

  bool canHandle(const ProcessContext<NumericType, D> &context) const override {
    return context.flags.isCellSet;
  }
};

} // namespace viennaps
