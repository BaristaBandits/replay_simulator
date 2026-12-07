/* Stream filter for Nasdaq TotalView-ITCH 5.0 BinaryFILE data.
 *
 * Reads the uncompressed feed on stdin (each message preceded by a 2-byte
 * big-endian length) and writes, in the same framing, only:
 *   - system event messages ('S'), so the reader can check the stream ended, and
 *   - messages whose stock locate equals the locate of SYMBOL, as assigned by the
 *     day's stock directory ('R') message.
 * Usage: itch_filter SYMBOL < day.itch > symbol.itch
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "usage: %s SYMBOL\n", argv[0]); return 2; }
    char sym[8]; memset(sym, ' ', 8);
    size_t n = strlen(argv[1]); if (n > 8) n = 8; memcpy(sym, argv[1], n);

    static char inbuf[1 << 20], outbuf[1 << 20];
    setvbuf(stdin, inbuf, _IOFBF, sizeof inbuf);
    setvbuf(stdout, outbuf, _IOFBF, sizeof outbuf);

    unsigned char hdr[2], msg[65536];
    int locate = -1;
    unsigned long long total = 0, kept = 0;
    for (;;) {
        size_t r = fread(hdr, 1, 2, stdin);
        if (r == 0) break;
        if (r != 2) { fprintf(stderr, "itch_filter: truncated length prefix\n"); return 1; }
        unsigned len = ((unsigned)hdr[0] << 8) | hdr[1];
        if (len == 0) continue;
        if (fread(msg, 1, len, stdin) != len) { fprintf(stderr, "itch_filter: truncated message\n"); return 1; }
        total++;
        int loc = len >= 3 ? ((msg[1] << 8) | msg[2]) : -2;
        if (msg[0] == 'R' && len >= 19 && memcmp(msg + 11, sym, 8) == 0) locate = loc;
        if (msg[0] == 'S' || (locate >= 0 && loc == locate)) {
            fwrite(hdr, 1, 2, stdout); fwrite(msg, 1, len, stdout); kept++;
        }
    }
    fflush(stdout);
    fprintf(stderr, "itch_filter: %llu messages read, %llu kept, locate=%d\n", total, kept, locate);
    return locate >= 0 ? 0 : 3;
}
