// Response shapes of the FastAPI backend (Pydantic models in backend/schemas.py), written as
// JSDoc @typedef comments. They are documentation only: nothing here runs, and nothing checks
// them at runtime. Editors (VS Code) read them to show hints and autocompletion.
// Field names mirror the JSON exactly. NaN / Infinity in metrics.json arrive as null.

/**
 * State of the background `run_evaluation.py` job.
 * @typedef {object} EvalStatus
 * @property {'idle' | 'running' | 'done' | 'error'} status
 * @property {string | null} started_at
 * @property {string | null} error
 */

/**
 * POST /api/performance/run (an EvalStatus plus a message for the toast).
 * @typedef {EvalStatus & { message: string }} EvalRunResponse
 */

/**
 * GET /api/health
 * @typedef {object} Health
 * @property {'ok' | 'error'} status
 * @property {string | null} load_error
 */

/**
 * @typedef {object} Subject
 * @property {string} subject
 * @property {number} count
 * @property {number} n_train
 * @property {string} thumbnail_url
 */

/**
 * GET /api/dataset/subjects
 * @typedef {object} SubjectList
 * @property {number} count
 * @property {number} total_images
 * @property {Subject[]} subjects
 */

/** @typedef {'train' | 'test' | 'excluded'} PhotoSplit */

/**
 * @typedef {object} Photo
 * @property {number} index
 * @property {string} name "sXX/NN"
 * @property {string} image_url
 * @property {string} thumbnail_url
 * @property {string | null} face_url
 * @property {PhotoSplit} split
 */

/**
 * GET /api/dataset/subjects/{subject} (a Subject plus its photos).
 * @typedef {Subject & { photos: Photo[] }} SubjectDetail
 */

/**
 * @typedef {object} Box
 * @property {number} x
 * @property {number} y
 * @property {number} w
 * @property {number} h
 */

/**
 * POST /api/detect
 * @typedef {object} DetectResult
 * @property {boolean} found
 * @property {Box | null} box
 * @property {number | null} score
 * @property {number} min_score
 * @property {string | null} method
 * @property {number | null} hog
 * @property {number | null} ncc
 * @property {number} n_skin_regions
 * @property {boolean} grayscale
 * @property {boolean} color_input
 * @property {{ width: number, height: number }} image_size
 * @property {number} timing_ms
 * @property {string} original PNG data URL
 * @property {string} annotated PNG data URL
 * @property {string | null} face PNG data URL
 * @property {'upload' | 'dataset'} source
 * @property {string} [dataset_path]
 * @property {string} [subject]
 * @property {number} [index]
 * @property {boolean} [in_training_set]
 */

/**
 * @typedef {object} Match
 * @property {number} rank
 * @property {string} subject
 * @property {number} distance
 * @property {string} match_name
 * @property {string} thumbnail
 */

/**
 * POST /api/recognize: every DetectResult field plus the fields below.
 * @typedef {DetectResult & RecognizeFields} RecognizeResult
 */

/**
 * @typedef {object} RecognizeFields
 * @property {number} k
 * @property {string | null} predicted_subject
 * @property {number | null} distance nearest distance; the UI applies the unknown threshold
 * @property {Match[]} top_matches
 * @property {number[]} weights
 * @property {string | null} reconstruction
 * @property {number | null} reconstruction_error
 * @property {string} [true_subject]
 * @property {number} [recognition_ms]
 */

/**
 * GET /api/model/info
 * @typedef {object} ModelInfo
 * @property {number} k
 * @property {number} n_components
 * @property {number} n_train
 * @property {number} variance_at_k
 * @property {Record<string, number>} k_for_variance keys "0.9", "0.95", "0.99"
 * @property {number[]} explained_variance
 * @property {number[]} cumulative_variance
 * @property {string} mean_face
 * @property {{ index: number, variance_ratio: number, image: string }[]} eigenfaces
 */

/**
 * GET /api/model/reconstruct
 * @typedef {object} Reconstruction
 * @property {boolean} in_training_set
 * @property {string} original
 * @property {{ k: number, image: string, error: number }[]} reconstructions
 */

/**
 * @typedef {object} Roc
 * @property {(number | null)[]} fpr
 * @property {(number | null)[]} tpr
 * @property {(number | null)[]} [thresholds]
 */

/**
 * GET /api/performance (output/eval/metrics.json)
 * @typedef {object} Metrics
 * @property {number} k
 * @property {number} n_test
 * @property {{
 *   rank1_accuracy: number,
 *   n_correct: number,
 *   description?: string,
 * }} identification
 * @property {{
 *   roc: Roc,
 *   auc: number,
 *   eer: number,
 *   eer_threshold: number | null,
 *   n_genuine: number,
 *   n_impostor: number,
 *   at_eer_threshold: { accuracy: number, precision: number, recall: number, f1: number },
 *   description?: string,
 * }} verification
 * @property {{ k: number, auc: number, eer: number, rank1_accuracy: number, roc: Roc }[]} [per_k]
 */

/**
 * Image to send to /api/detect or /api/recognize: an upload or a dataset photo "sXX/NN".
 * @typedef {object} ImageInput
 * @property {File | null} [file]
 * @property {string | null} [datasetPath]
 */

/**
 * The image chosen in the ImageSource widget, with a human-readable label.
 * @typedef {ImageInput & { label: string }} ImageSelection
 */

// No runtime exports: other files refer to these with `import('../types').Name` in JSDoc.
export {}
