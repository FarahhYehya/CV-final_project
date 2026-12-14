// Response shapes of the FastAPI backend (Pydantic models in backend/schemas.py), written as
// JSDoc @typedef comments. They are documentation only: nothing here runs, and nothing checks
// them at runtime. Editors (VS Code) read them to show hints and autocompletion.
// Field names mirror the JSON exactly. NaN / Infinity in metrics.json arrive as null.

/**
 * State of the background `run_evaluation.py` job.
 * @typedef {object} EvalStatus
 * @property {'idle' | 'running' | 'done' | 'error'} status
 * @property {string | null} started_at
 * @property {string | null} finished_at
 * @property {string | null} error
 * @property {string} log_tail
 * @property {boolean} [metrics_available]
 */

/**
 * POST /api/performance/run (an EvalStatus plus two fields).
 * @typedef {EvalStatus & { started: boolean, message: string }} EvalRunResponse
 */

/**
 * GET /api/health
 * @typedef {object} Health
 * @property {string} status
 * @property {boolean} models_loaded
 * @property {string | null} load_error
 * @property {number | null} n_faces
 * @property {number | null} n_train
 * @property {number | null} n_test
 * @property {number | null} n_subjects
 * @property {number | null} k
 * @property {boolean} metrics_available
 * @property {EvalStatus} evaluation
 */

/**
 * @typedef {object} Subject
 * @property {string} subject
 * @property {number | null} label
 * @property {number} count
 * @property {number[]} indices
 * @property {number} n_train
 * @property {number | null} cover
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
 * @property {boolean} [in_test_set]
 */

/**
 * @typedef {object} Match
 * @property {number} rank
 * @property {number} label
 * @property {string} subject
 * @property {number} distance
 * @property {string} match_name
 * @property {number} dataset_index
 * @property {boolean} accepted
 * @property {string} thumbnail
 */

/**
 * POST /api/recognize: every DetectResult field plus the fields below.
 * @typedef {DetectResult & RecognizeFields} RecognizeResult
 */

/**
 * @typedef {object} RecognizeFields
 * @property {number} k
 * @property {number | null} threshold
 * @property {string} threshold_source
 * @property {number | null} predicted_label
 * @property {string | null} predicted_subject
 * @property {number | null} distance
 * @property {boolean | null} unknown
 * @property {Match[]} top_matches
 * @property {number[]} weights
 * @property {string | null} reconstruction
 * @property {number | null} reconstruction_error
 * @property {boolean | null} correct
 * @property {string} [true_subject]
 * @property {number} [recognition_ms]
 */

/**
 * GET /api/model/info
 * @typedef {object} ModelInfo
 * @property {number} k
 * @property {number} skip
 * @property {number} n_components
 * @property {number} n_train
 * @property {number} n_classes
 * @property {number} n_test
 * @property {number} variance_at_k
 * @property {Record<string, number>} k_for_variance keys "0.9", "0.95", "0.99"
 * @property {number[]} explained_variance
 * @property {number[]} cumulative_variance
 * @property {string} mean_face
 * @property {{ index: number, variance_ratio: number, image: string }[]} eigenfaces
 * @property {string} summary
 */

/**
 * GET /api/model/reconstruct
 * @typedef {object} Reconstruction
 * @property {string} subject
 * @property {number} index
 * @property {boolean} in_training_set
 * @property {string} original
 * @property {number} n_components
 * @property {number} model_k
 * @property {{ k: number, image: string, error: number }[]} reconstructions
 */

/**
 * @typedef {object} Roc
 * @property {(number | null)[]} fpr
 * @property {(number | null)[]} tpr
 * @property {(number | null)[]} [thresholds]
 */

/**
 * @typedef {object} Hist
 * @property {number[]} bins bin edges (length counts + 1) or bin centres (length counts)
 * @property {number[]} counts
 */

/**
 * GET /api/performance (output/eval/metrics.json)
 * @typedef {object} Metrics
 * @property {string} generated_at
 * @property {number} k
 * @property {number} n_train
 * @property {number} n_test
 * @property {number} n_classes
 * @property {{
 *   rank1_accuracy: number,
 *   n_correct: number,
 *   cmc: { ranks: number[], accuracy: number[] },
 *   per_class_accuracy: Record<string, number>,
 *   macro_precision: number,
 *   macro_recall: number,
 *   macro_f1: number,
 *   confusion_matrix: number[][],
 * }} identification
 * @property {{
 *   roc: Roc,
 *   auc: number,
 *   eer: number,
 *   eer_threshold: number | null,
 *   n_genuine: number,
 *   n_impostor: number,
 *   genuine_hist: Hist,
 *   impostor_hist: Hist,
 *   description?: string,
 * }} verification
 * @property {{ roc: Roc, auc: number, description?: string } | null} [open_set]
 * @property {{ roc: Roc, auc: number, rejection_rate: number[], accuracy_accepted: number[] } | null} [rejection]
 * @property {{ k: number, auc: number, eer: number, rank1_accuracy: number, roc: Roc }[]} [per_k]
 * @property {{
 *   roc: Roc,
 *   auc: number,
 *   detection_rate_at_0_5: number,
 *   false_positive_rate_at_0_5: number,
 *   n_positive: number,
 *   n_negative: number,
 *   description?: string,
 * } | null} [detection]
 */

/**
 * @typedef {object} Figure
 * @property {string} group
 * @property {string} name
 * @property {string} file
 * @property {string} path
 * @property {string} url
 * @property {number} size_bytes
 */

/**
 * GET /api/figures
 * @typedef {object} FigureList
 * @property {number} count
 * @property {Figure[]} figures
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
