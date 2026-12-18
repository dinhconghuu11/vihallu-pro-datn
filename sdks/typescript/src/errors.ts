export class ViHalluError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'ViHalluError'
  }
}

export class ViHalluAuthError extends ViHalluError {
  readonly statusCode: number
  constructor(message: string, statusCode: number) {
    super(message)
    this.name = 'ViHalluAuthError'
    this.statusCode = statusCode
  }
}

export class ViHalluRateLimitError extends ViHalluError {
  constructor(message: string) {
    super(message)
    this.name = 'ViHalluRateLimitError'
  }
}

export class ViHalluGuardrailError extends ViHalluError {
  readonly statusCode?: number
  readonly causeError?: unknown

  constructor(message: string, options?: { statusCode?: number; cause?: unknown }) {
    super(message)
    this.name = 'ViHalluGuardrailError'
    this.statusCode = options?.statusCode
    this.causeError = options?.cause
  }
}
