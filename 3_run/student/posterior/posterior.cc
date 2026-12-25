#include <stdint.h>
#include <stdio.h>

#include "posterior.h"


/**
 * @brief Default constructor for posterior handler
 *
 * @param history_length Number of past model outputs du consider.
 * @param trigger_threshold_single Threshold value between 0 and 255 for moving average.
 * @param suppression_ms For how many my a new detection should be ignored.
 * @param category_count Number of used labels.

 */
PosteriorHandler::PosteriorHandler(uint32_t history_length, uint8_t trigger_threshold_single,
                                   uint32_t suppression_ms, uint32_t category_count,
                                   uint32_t first_trigger_category)
    : posterior_history_length_(history_length),
      posterior_trigger_threshold_(trigger_threshold_single * history_length),
      posterior_suppression_ms_(suppression_ms),
      posterior_category_count_(category_count),
      first_trigger_category_(first_trigger_category) {

  history_.assign(static_cast<size_t>(posterior_history_length_) * posterior_category_count_, 0);

  sums_.assign(posterior_category_count_, 0);

}

/**
 * @brief Destructor for posterior handler class
 */
PosteriorHandler::~PosteriorHandler() {



}

/**
 * @brief Implementation of posterior hanlding algorithm.
 *
 * @param new_posteriors The raw model outputs with unsigned 8-bit values.
 * @param time_ms Timestamp for posterior handling (ms).
 * @param top_category_index The index of the detected category/label returned by pointer.
 * @param trigger Flag which should be raised to true if a new detection is available.
 *
 * @return ESP_OK if no error occured.
 */
esp_err_t PosteriorHandler::Handle(uint8_t* new_posteriors, uint32_t time_ms,
                                   size_t* top_category_index, bool* trigger) {



  if (!new_posteriors || !top_category_index || !trigger ||
      posterior_history_length_ == 0 ||
      posterior_category_count_ == 0) {
    return ESP_ERR_INVALID_ARG;
  }

  *trigger = false;

  uint32_t max_sum = 0;
  size_t best_category = 0;

  // Replace the oldest frame and update each sum in constant time.
  for (size_t i = 0; i < posterior_category_count_; i++) {
    const size_t pos = write_index_ * posterior_category_count_ + i;

    sums_[i] -= history_[pos];
    history_[pos] = new_posteriors[i];
    sums_[i] += new_posteriors[i];

    if (sums_[i] > max_sum) {
      max_sum = sums_[i];
      best_category = i;
    }
  }

  write_index_ = (write_index_ + 1) % posterior_history_length_;

  // Keep the current prediction up to date even while triggers are suppressed.
  *top_category_index = best_category;

  const bool suppression_finished =
      !has_triggered_ || (time_ms - last_trigger_time_ >= posterior_suppression_ms_);

  // The threshold is scaled by the window length, so no division is needed.
  if (best_category >= first_trigger_category_ &&
      max_sum > posterior_trigger_threshold_ && suppression_finished) {
    *trigger = true;
    last_trigger_time_ = time_ms;
    has_triggered_ = true;
  }


  return ESP_OK;
}
