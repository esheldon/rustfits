/*
 * Standalone cfitsio reproducer: cfitsio 4.8.0 cannot write a
 * tile-compressed floating-point image with the default dither seed.
 *
 * 4.8.0 added a range check to imcomp_get_compressed_image_par
 * (imcompress.c): ZDITHER0 must be in 1..N_RANDOM (10000), otherwise
 * "invalid ZDITHER0 value in file" / DATA_DECOMPRESSION_ERR (414).
 * But imcomp_init_table first writes ZDITHER0 with the *requested*
 * seed as a placeholder, "which may get updated later": 0 (the
 * default: choose from the clock) or -1 (choose from a checksum of the
 * first tile).  The real value replaces it only when the first tile is
 * compressed.  The header is re-read in between, so the new check
 * rejects the placeholder cfitsio itself has just written.
 *
 * This program
 *   1. writes float.fits, an uncompressed 2x2 float image, for fpack
 *      (run.sh runs `fpack float.fits`, which fails the same way);
 *   2. writes the same image compressed with RICE_1 through the
 *      library, with the default seed (0), seed -1 and seed 1.
 *
 * Expected with 4.8.0: status 414 for seeds 0 and -1, 0 for seed 1.
 * With 4.7.0 and earlier: 0 for all three.
 *
 * Build + run via run.sh in this directory.
 */
#include <stdio.h>
#include "fitsio.h"

static float pix[4] = {1.0f, 2.0f, 3.0f, 4.0f};
static long naxes[2] = {2, 2};

static void report(const char *what, int status) {
    printf("%-44s status = %d\n", what, status);
    if (status) fits_report_error(stdout, status);
}

/* seed 0 is the library default; it is not set explicitly. */
static void write_compressed(const char *fname, int seed) {
    fitsfile *f = NULL;
    int status = 0;
    char what[80];

    fits_create_file(&f, fname, &status);
    fits_set_compression_type(f, RICE_1, &status);

    if (seed != 0) fits_set_dither_seed(f, seed, &status);

    fits_create_img(f, FLOAT_IMG, 2, naxes, &status);
    fits_write_img(f, TFLOAT, 1, 4, pix, &status);

    snprintf(what, sizeof what, "compressed float image, dither seed %d", seed);

    report(what, status);

    status = 0;
    fits_close_file(f, &status);
}

int main(void) {
    fitsfile *f = NULL;
    int status = 0;
    float version;

    fits_get_version(&version);
    printf("CFITSIO version %.3f\n", version);

    fits_create_file(&f, "!float.fits", &status);
    fits_create_img(f, FLOAT_IMG, 2, naxes, &status);
    fits_write_img(f, TFLOAT, 1, 4, pix, &status);
    fits_close_file(f, &status);

    report("uncompressed float image (float.fits)", status);

    write_compressed("!seed_default.fits", 0);
    write_compressed("!seed_checksum.fits", -1);
    write_compressed("!seed_1.fits", 1);
    return 0;
}
