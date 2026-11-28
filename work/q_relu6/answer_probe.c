/* Host probe: read dets from a file and call the real logic.c make_answer.
 * usage: answer_probe INTENT "normalized question" dets.txt
 * dets line: cls score x1 y1 x2 y2
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "logic.h"

int main(int argc, char **argv)
{
    if (argc < 4) { fprintf(stderr, "usage: %s INTENT Q DETS\n", argv[0]); return 2; }
    const char *name = argv[1];
    int intent = -1;
    for (int i = 0; i < NUM_INTENTS; i++) if (!strcmp(INTENT_NAMES[i], name)) intent = i;
    if (intent < 0) { fprintf(stderr, "bad intent %s\n", name); return 2; }
    static det_t d[200];
    int n = 0;
    FILE *f = fopen(argv[3], "r");
    if (!f) { perror("dets"); return 2; }
    while (n < 200 && fscanf(f, "%d %f %f %f %f %f",
                             &d[n].cls, &d[n].score, &d[n].x1, &d[n].y1, &d[n].x2, &d[n].y2) == 6) n++;
    fclose(f);
    char out[256];
    make_answer(intent, argv[2], d, n, out, sizeof out);
    puts(out);
    return 0;
}
