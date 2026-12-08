/* Optional exact voting accelerator for the catalog experiment.
 * Postings within each hash are sorted by (track, reference time).
 */
#include <stdint.h>
#include <stdlib.h>

int count_votes(const int32_t *post, const int32_t *sizes, const int32_t *qt,
                int32_t groups, int32_t tracks, int32_t *best) {
    const int32_t width = 2048, bias = 512;
    int32_t *hist = calloc((size_t)tracks * width, sizeof(int32_t));
    if (!hist) return 1;
    size_t i = 0;
    for (int32_t g = 0; g < groups; ++g) {
        int32_t prev = -1;
        for (int32_t h = 0; h < sizes[g]; ++h, ++i) {
            int32_t track = post[2*i];
            int32_t dt = post[2*i+1] - qt[g] + 1;
            int32_t bin = bias + (dt >= 0 ? dt/2 : -((-dt+1)/2));
            int32_t key = track * width + bin;
            if (track < 0 || track >= tracks || bin < 0 || bin >= width || key < prev) {
                free(hist);
                return 2;
            }
            if (key == prev) continue;
            prev = key;
            int32_t count = ++hist[key];
            if (count > best[track]) best[track] = count;
        }
    }
    free(hist);
    return 0;
}
