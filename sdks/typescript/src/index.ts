export { ViHalluClient, computeContextHash } from './client.js'
export {
  ViHalluAuthError,
  ViHalluError,
  ViHalluGuardrailError,
  ViHalluRateLimitError,
} from './errors.js'
export type {
  ClaimResult,
  ClassProbabilities,
  EvidenceSpan,
  FailMode,
  FeedbackRequest,
  FeedbackResponse,
  GuardrailVerdict,
  HallucinationLabel,
  PolicyConfig,
  PolicyPreset,
  SymbolicSignals,
  VerifyOptions,
  VerifyRequest,
  VerifyResponse,
  ViHalluClientConfig,
} from './types.js'
