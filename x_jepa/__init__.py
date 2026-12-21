from x_jepa.x_jepa import (
    Agent,
    AgentRolloutWrapper,
    WorldModel,
    WorldModelLoss,
    dynamic_rollout_loss_weights,
    rollout_return,
    make_rollout_fitness
)

from x_jepa.test_time import (
    LoRAHook,
    TestTimeAdapter,
    adajepa_module_paths,
    gradient_path_module_paths,
    last_swiglu_ffn_lora_paths
)

from x_jepa.regularizers import (
    SigReg,
    VISReg,
    sigreg_loss,
    WeightStandardizedLinear,
    LeVJEPA,
    LeVJEPALosses,
    OrthogonalSubspaces,
    factor_activity_loss,
    encoder_variance_loss
)

from x_jepa.state_heads import (
    StateDecoder,
    StateValue,
    StateSpaceHeads,
    state_space_fitness,
    n_step_returns
)

from x_jepa.log_depth_recurrent import LogDepthRecurrentModel

from x_jepa.usf import UniversalSuccessorFeatures

from x_jepa.anchor import (
    WorldModelAnchor,
    encode_wm_pair,
    sync_agent_ema_
)

from x_jepa.intrinsic import (
    LearnableNovelty,
    LearnableNoveltyReward
)

from x_jepa.crl_planning import (
    HypersphericalInfoNCE,
    cayley_rotation,
    l2norm,
    FIFOBuffer,
    CRLBatch,
    XJepaCRLLearner,
    CSlerpPlan,
    c_slerp_plan,
    SUBGOAL_METHODS,
    SubgoalPlan,
    SubgoalProposal,
    propose_subgoals,
    XJepaCRLPlanner,
    subgoal_fitness
)
