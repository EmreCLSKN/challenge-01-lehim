// tablo_yeri.c: parca yuklenirken C7x ara alaninda nereye yaziliyor? Alan once desenle doldurulur, yuklemeden sonra desenden farkli yerler listelenir.
// ./tablo_yeri <tutucu> <parca>...      cikti: parca, sonra [baslangic, uzunluk] (bayt) listesi
#include <fcntl.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <itidl_rt.h>
#define SPAN (40L << 20)
#define PATTERN 0xA5C3A5C3A5C3A5C3ULL
#define JOIN 512                                 /* bayt: aralari bundan kisa olan yerler tek bolge sayilir */
int appInit(void); int appDeInit(void);
static void *slurp(const char *path, long *size) { FILE *f = fopen(path, "rb"); if (!f) { perror(path); exit(2); } fseek(f, 0, SEEK_END); *size = ftell(f); rewind(f); void *p = malloc(*size); if (fread(p, 1, *size, f) != (size_t)*size) exit(2); fclose(f); return p; }
static int32_t say(const char *format, va_list arg) { return vfprintf(stderr, format, arg); }
static void *load(const char *folder) {
    char path[512]; long net_size, io_size; snprintf(path, sizeof path, "%s/subgraph_0_tidl_net.bin", folder); void *net = slurp(path, &net_size); snprintf(path, sizeof path, "%s/subgraph_0_tidl_io_1.bin", folder); void *io = slurp(path, &io_size);
    sTIDLRT_Params_t prms; void *handle = NULL; TIDLRT_setParamsDefault(&prms); prms.netPtr = net; prms.ioBufDescPtr = io; prms.net_capacity = net_size; prms.io_capacity = io_size; prms.coreNum = 1; prms.TIDLVprintf = say; prms.releaseIOTensorsAtCreate = 1;
    if (TIDLRT_create(&prms, &handle)) { printf("create hata %s\n", folder); appDeInit(); exit(4); } free(net); return handle; }
int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IOLBF, 0); int memory = open("/dev/mem", O_RDWR | O_SYNC); volatile uint64_t *heap = mmap(NULL, SPAN, PROT_READ | PROT_WRITE, MAP_SHARED, memory, 0x880000000LL); if (memory < 0 || heap == MAP_FAILED || appInit()) return 3;
    for (int k = 2; k < argc; k++) {
        TIDLRT_delete(load(argv[1]));
        for (long word = 20480 / 8; word < SPAN / 8; word++) heap[word] = PATTERN;
        __sync_synchronize(); void *handle = load(argv[k]); long from = -1, to = -1, total = 0; int count = 0; const char *name = strrchr(argv[k], '/') + 1; printf("BOLGE %s", name);
        for (long word = 20480 / 8; word <= SPAN / 8; word++) {
            int touched = word < SPAN / 8 && heap[word] != PATTERN;
            if (touched && from >= 0 && word * 8 - to <= JOIN) { to = word * 8 + 8; continue; }
            if (touched || word == SPAN / 8) { if (from >= 0) { printf(" %ld+%ld", from, to - from); total += to - from; count++; } from = word * 8; to = from + 8; }
        }
        printf(" | %d bolge, %ld bayt\n", count, total); TIDLRT_delete(handle);
    }
    appDeInit(); return 0; }
