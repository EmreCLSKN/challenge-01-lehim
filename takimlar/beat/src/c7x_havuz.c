/* dosya: c7x_havuz.c — v2 (parçaların hepsi yüklü dururken dolan üç TI havuzu genişletildi): TI kitaplıklarının bellek kullanımını SAM3'e uydurur
 *
 * LD_PRELOAD ile yalnız C7x sürecine yüklenir (sam3_hizli.py kendisi yapar). Üç işi var:
 *  1. ORTAK KOPYA: aynı ağ dosyası birden çok kez yüklenirse (algılama parçaları iki çekirdekte de var; yuva tutucular) 512 MB'lık ortak
 *     bellekte TEK kopya tutulur. Yalnız havuz_ac/havuz_kapat arasında ve yalnız o ağın belleği için etkindir.
 *  2. NESNELER: OpenVX'in "kullanıcı veri nesnesi" havuzu 96'da doluyor (parça başına 5, yani ~19 parça); dolunca normal bellekten verilir.
 *  3. TUTAMAÇLAR: TIDL-RT en çok 32 parça tutamacı veriyor; onlar baştan normal bellekten verilir.
 * Nesneler ve tutamaçlar yalnız ARM tarafındaki kayıt yapılarıdır. DİKKAT: TI kitaplığı nesneyi bıraktıktan SONRA da okuyor (sabit havuzda
 * zararsız); bu yüzden bellek sisteme geri verilmez, boş işaretlenip yeniden kullanılır.
 *
 * Derleme (kartta): gcc -O2 -fno-builtin -fno-tree-loop-distribute-patterns -shared -fPIC -o c7x_havuz.so c7x_havuz.c -ldl -lpthread
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;

/* ==== 1. Ortak kopya ==== */
#define SLOTS 64
#define LARGE 1000000                            /* bayt: bundan küçük kopya ve sıfırlamalara hiç bakılmaz */

/* changed: TIDL kurulumda dosyanın içindeki ~8 sözcüğe (eski adres artıkları, bayraklar) kendi değerini yazıyor. Yeniden kullanmadan önce bulunup
 * özgün değerine döndürülür: TIDL hep taze kopya görür. */
#define MAX_CHANGED 64
typedef struct { const void *net; unsigned size; void *shared; unsigned length; int filled, checked, changes; unsigned changed[MAX_CHANGED]; } Slot;
static Slot slots[SLOTS];
static int slot_count;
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

void havuz_ac(const void *net, unsigned size) { current_net = net; current_size = size; current = NULL; scratch = NULL; }
void havuz_kapat(void) { current_net = NULL; current = NULL; scratch = NULL; }

void *appMemAlloc(unsigned heap, unsigned size, unsigned align) {
    find_ti();
    if (!current_net || size < LARGE) return real_alloc(heap, size, align);
    if (current || size < current_size || size > current_size + 4096) return scratch = real_alloc(heap, size, align);
    pthread_mutex_lock(&lock);
    Slot *slot = NULL;
    for (int index = 0; index < slot_count && !slot; index++) if (slots[index].net == current_net) slot = &slots[index];
    if (!slot && slot_count < SLOTS) {
        void *shared = real_alloc(heap, size, align);
        if (shared) { slot = &slots[slot_count++]; slot->net = current_net; slot->size = size; slot->shared = shared; slot->length = current_size; slot->filled = slot->checked = slot->changes = 0; }
    }
    pthread_mutex_unlock(&lock);
    current = slot;
    if (slot) find_changes(slot);
    if (slot && slot->filled) {
        const int *from = slot->net; int *to = slot->shared;
        for (int index = 0; index < slot->changes; index++) to[slot->changed[index]] = from[slot->changed[index]];
        if (slot->changes) real_wb(slot->shared, slot->size);      /* tek çağrı yeter: çekirdek zaten bölgenin tamamını boşaltıyor (~1 ms) */
    }
    return slot ? slot->shared : real_alloc(heap, size, align);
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


/* ==== 2. Nesneler ==== */
#define KINDS 64
#define EXTRAS 4096
#define HANDLE_BYTES 0x34988                     /* TIDL-RT 11.0.0'da parça tutamacının boyu (tidlrt_alloc_handle'ın makine kodundan) */
#define LARGEST 1000000                          /* bayt: bundan büyük "yapı boyu" ölçüm hatasıdır */

static struct { int type, seen, full; uintptr_t last; long size; } kinds[KINDS];      /* full: havuz dolu, TI'e boşuna sorulmaz (her soruşta uyarı basıyor) */
static struct { void *memory; int kind, used; } extras[EXTRAS];      /* normal bellekten verilenler; kind -1: tutamaç */
static int kind_count, extra_count;
static void *(*real_object)(int);
static int (*real_release)(void *);

static void find_objects(void) {
    if (real_object) return;
    void *library = dlopen("libtivision_apps.so.11.0.0", RTLD_NOLOAD | RTLD_LAZY);
    if (!library) library = dlopen("libtivision_apps.so", RTLD_NOLOAD | RTLD_LAZY);
    if (library) { real_release = (int (*)(void *))dlsym(library, "ownObjectFree"); real_object = (void *(*)(int))dlsym(library, "ownObjectAlloc"); }
    if (!real_object || !real_release) { fprintf(stderr, "c7x_havuz: TI islevleri bulunamadi\n"); abort(); }
}

/* Boş bekleyen aynı türden belleği verir, yoksa yenisini ayırır. Kilit çağırandadır */
static void *take(int kind, long size) {
    int place = 0;
    while (place < extra_count && (extras[place].used || extras[place].kind != kind)) place++;
    if (place == EXTRAS) return NULL;
    if (place == extra_count) {
        if (!(extras[place].memory = malloc(size))) return NULL;
        extras[place].kind = kind; extra_count++;
    }
    extras[place].used = 1;
    return memset(extras[place].memory, 0, size);
}

static int give_back(const void *memory) {
    for (int place = 0; place < extra_count; place++) if (extras[place].memory == memory) { extras[place].used = 0; return 1; }
    return 0;
}

void *ownObjectAlloc(int type) {
    pthread_mutex_lock(&lock);
    find_objects();
    int kind = 0;
    while (kind < kind_count && kinds[kind].type != type) kind++;
    if (kind == kind_count && kind_count < KINDS) { kinds[kind].type = type; kinds[kind].size = LARGEST; kind_count++; }
    void *object = kind < kind_count && kinds[kind].full ? NULL : real_object(type);
    if (kind < kind_count && object) {
        long gap = kinds[kind].seen ? labs((long)((uintptr_t)object - kinds[kind].last)) : 0;
        if (gap && gap < kinds[kind].size) kinds[kind].size = gap;
        kinds[kind].last = (uintptr_t)object; kinds[kind].seen++;
    } else if (kind < kind_count && kinds[kind].seen > 3 && kinds[kind].size < LARGEST) {
        kinds[kind].full = 1;
        object = take(kind, kinds[kind].size);
    }
    pthread_mutex_unlock(&lock);
    return object;
}

int ownObjectFree(void *object) {
    pthread_mutex_lock(&lock);
    find_objects();
    int status = 0;
    if (!object || !give_back(object)) { status = real_release(object); for (int kind = 0; kind < kind_count; kind++) kinds[kind].full = 0; }      /* havuzda yer açıldı */
    pthread_mutex_unlock(&lock);
    return status;
}

/* ==== 3. Tutamaçlar ==== */
/* TIDL-RT'nin 32'lik tutamaç havuzunun yerine */
void *tidlrt_alloc_handle(void) { pthread_mutex_lock(&lock); void *handle = take(-1, HANDLE_BYTES); pthread_mutex_unlock(&lock); return handle; }
void tidlrt_free_handle(void *handle) { pthread_mutex_lock(&lock); give_back(handle); pthread_mutex_unlock(&lock); }
