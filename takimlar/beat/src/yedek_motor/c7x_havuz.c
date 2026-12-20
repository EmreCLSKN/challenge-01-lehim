/* dosya: c7x_havuz.c — v1: ağ dosyalarını C7x ile ortak bellekte hazır tutar; parça yükleme süresi yarıya iner
 *
 * Neden: TIDL bir parçayı her kurduğunda ağ dosyası için ortak bellek ayırıyor, sıfırlıyor, dosyayı kopyalıyor, önbelleği boşaltıyor, silerken
 * geri veriyor. Büyük parçada bu ~25 ms'dir ve içerik her karede AYNIDIR. Burada o bellek ilk yüklemede doldurulur ve saklanır; sonraki
 * yüklemelerde ayırma, sıfırlama ve kopyalama atlanır. Kartta 10 kare sonra zincirin bütün adımları havuzsuz hâliyle bayt bayt aynı çıktı.
 *
 * Araya girme LD_PRELOAD iledir ve yalnız havuz_ac/havuz_kapat arasında, yalnız o ağın belleği için etkindir; başka her çağrı olduğu gibi geçer.
 * Derleme (kartta): gcc -O2 -fno-builtin -fno-tree-loop-distribute-patterns -shared -fPIC -o c7x_havuz.so c7x_havuz.c -ldl       sam3_hizli.py C7x süreci için kendisi yükler
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>

#define SLOTS 64
#define LARGE 1000000                            /* bayt: bundan küçük kopya ve sıfırlamalara hiç bakılmaz */

/* changed: TIDL kurulumda dosyanın içindeki ~8 sözcüğe (eski adres artıkları, bayraklar) kendi değerini yazıyor. İlk kullanımdan sonra bulunur,
 * her yeniden kullanımdan önce özgün değerine döndürülür: TIDL hep taze kopya görür. */
#define MAX_CHANGED 64
typedef struct { const void *net; unsigned size; void *shared; unsigned length; int filled, checked, changes; unsigned changed[MAX_CHANGED]; } Slot;
static Slot slots[SLOTS];
static int slot_count;
static unsigned pool_bytes, pool_limit;       /* sınırı zincir verir (havuz_sinir); dolunca yeni ağ eski yolla yüklenir */
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static __thread const void *current_net;         /* bu iş parçacığının şu an kurduğu ağ */
static __thread unsigned current_size;
static __thread Slot *current;                   /* o ağın havuzdaki yeri (bellek istendikten sonra) */
static __thread void *scratch;                   /* kurulumda ayrılıp hiç kullanılmayan giriş/çıkış tamponu: sıfırlanması gereksiz */

/* Gerçek işlevler kütüphane yüklenirken bir kez bulunur. Ondan önce gelen memset/memcpy çağrıları aşağıdaki sade döngülerle karşılanır;
 * derleyici bu döngüleri yeniden memset/memcpy çağrısına çevirmemeli (-fno-tree-loop-distribute-patterns), yoksa sonsuz özyineleme olur. */
static void *(*real_alloc)(unsigned, unsigned, unsigned);
static int (*real_free)(unsigned, void *, unsigned), (*real_inv)(void *, unsigned), (*real_wb)(void *, unsigned);
static void *(*real_copy)(void *, const void *, size_t), *(*real_set)(void *, int, size_t);

__attribute__((constructor)) static void find_real(void) {
    void *copy = dlsym(RTLD_NEXT, "memcpy"), *set = dlsym(RTLD_NEXT, "memset");
    real_copy = (void *(*)(void *, const void *, size_t))copy; real_set = (void *(*)(void *, int, size_t))set;
}

/* TI kütüphanesi Python'dan yerel kapsamda yüklenir: RTLD_NEXT onu görmez, açık olan kopyasından aranır */
static void find_ti(void) {
    if (real_alloc) return;
    void *library = dlopen("libtivision_apps.so.11.0.0", RTLD_NOLOAD | RTLD_LAZY);
    if (!library) library = dlopen("libtivision_apps.so", RTLD_NOLOAD | RTLD_LAZY);
    if (!library) { fprintf(stderr, "c7x_havuz: libtivision_apps yuklu degil\n"); abort(); }
    real_free = (int (*)(unsigned, void *, unsigned))dlsym(library, "appMemFree"); real_inv = (int (*)(void *, unsigned))dlsym(library, "appMemCacheInv");
    real_wb = (int (*)(void *, unsigned))dlsym(library, "appMemCacheWb"); real_alloc = (void *(*)(unsigned, unsigned, unsigned))dlsym(library, "appMemAlloc");
    if (!real_free || !real_inv || !real_wb || !real_alloc) { fprintf(stderr, "c7x_havuz: TI islevleri bulunamadi\n"); abort(); }
}

void havuz_ac(const void *net, unsigned size) { current_net = net; current_size = size; current = NULL; scratch = NULL; }
void havuz_kapat(void) { current_net = NULL; current = NULL; scratch = NULL; }

void *appMemAlloc(unsigned heap, unsigned size, unsigned align) {
    find_ti();
    if (!current_net || size < LARGE) return real_alloc(heap, size, align);
    if (current || size < current_size || size > current_size + 4096) return scratch = real_alloc(heap, size, align);
    pthread_mutex_lock(&lock);
    Slot *slot = NULL;
    for (int index = 0; index < slot_count && !slot; index++) if (slots[index].net == current_net) slot = &slots[index];
    if (!slot && slot_count < SLOTS && pool_bytes + size <= pool_limit) {
        void *shared = real_alloc(heap, size, align);
        if (shared) { pool_bytes += size; slot = &slots[slot_count++]; slot->net = current_net; slot->size = size; slot->shared = shared; slot->length = current_size; slot->filled = slot->checked = slot->changes = 0; }
    }
    pthread_mutex_unlock(&lock);
    current = slot;
    if (slot && slot->filled) {
        const int *from = slot->net; int *to = slot->shared;
        for (int index = 0; index < slot->changes; index++) to[slot->changed[index]] = from[slot->changed[index]];
        if (slot->changes) real_wb(slot->shared, slot->size);      /* tek çağrı yeter: çekirdek zaten bölgenin tamamını boşaltıyor (~1 ms) */
    }
    return slot ? slot->shared : real_alloc(heap, size, align);
}

static unsigned current_bytes(const Slot *slot) { return slot->length; }      /* dosyanın gerçek boyu (bellek biraz büyük ayrılabilir) */

static void find_changes(Slot *slot) {
    if (slot->checked || !slot->filled) return;
    real_inv(slot->shared, slot->size);
    const int *one = slot->net, *two = slot->shared;
    slot->changes = 0;
    for (unsigned place = 0; place < current_bytes(slot) / 4; place++)
        if (one[place] != two[place]) { if (slot->changes == MAX_CHANGED) { slot->filled = slot->changes = 0; return; } slot->changed[slot->changes++] = place; }      /* beklenmedik kadar çok: bu ağ hep yeniden kopyalanır */
    slot->checked = 1;
}

int appMemFree(unsigned heap, void *pointer, unsigned size) {
    find_ti();
    if (size >= LARGE) for (int index = 0; index < slot_count; index++) if (slots[index].shared == pointer) { find_changes(&slots[index]); return 0; }      /* havuzda kalır */
    return real_free(heap, pointer, size);
}

void *memset(void *target, int value, size_t size) {
    if (size >= LARGE && current_net && ((current && target == current->shared && current->filled) || (scratch && target == scratch))) return target;
    if (real_set) return real_set(target, value, size);
    for (size_t place = 0; place < size; place++) ((char *)target)[place] = (char)value;
    return target;
}

void *memcpy(void *target, const void *source, size_t size) {
    if (size >= LARGE && current && target == current->shared && source == current->net && current->filled) return target;
    if (real_copy) return real_copy(target, source, size);
    for (size_t place = 0; place < size; place++) ((char *)target)[place] = ((const char *)source)[place];
    return target;
}

int appMemCacheInv(void *pointer, unsigned size) { find_ti(); return current && pointer == current->shared && current->filled ? 0 : real_inv(pointer, size); }
int appMemCacheWb(void *pointer, unsigned size) { find_ti(); return current && pointer == current->shared && current->filled ? 0 : real_wb(pointer, size); }

/* Kurulum başarılı olunca çağrılır: kopya artık dolu ve DDR'a yazılmış sayılır */
void havuz_doldu(void) { if (current) current->filled = 1; }

/* Denetim: kullanım sırasında beklenenden başka yeri değişen ağ sayısı (0 olmalı) */
int havuz_denetle(void) {
    int broken = 0;
    for (int index = 0; index < slot_count; index++) {
        Slot *slot = &slots[index];
        if (!slot->checked) continue;
        real_inv(slot->shared, slot->size);
        const int *one = slot->net, *two = slot->shared; int known = 0;
        for (unsigned place = 0; place < current_bytes(slot) / 4; place++) {
            while (known < slot->changes && slot->changed[known] < place) known++;
            if (one[place] != two[place] && !(known < slot->changes && slot->changed[known] == place)) { broken++; break; }
        }
    }
    return broken;
}

void havuz_sinir(unsigned bytes) { pool_limit = bytes; }
int havuz_sayisi(void) { return slot_count; }
int havuz_mb(void) { return pool_bytes / 1000000; }
