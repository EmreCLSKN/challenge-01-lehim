/* dosya: c7x_zincir.c — v2 (sorgu çözücü de zincirde): SAM3'ün parçalarını ONNX Runtime olmadan, doğrudan TIDL-RT ile iki C7x çekirdeğinde sırayla çalıştırır
 *
 * Neden: ONNX Runtime bir parçayı 180 ms'de yüklüyordu, bunun yalnız ~70 ms'si C7x'in işiydi. Burada ağ dosyaları bir kez belleğe
 * alınır, yükleme ~104 ms'ye iner. Katmanların girdisi ve çıktısı C7x ile ORTAK bellektedir: aralarda kopya yoktur.
 *
 * Düzen: çekirdek başına bir iş parçacığı. Bir çekirdek hesaplarken öbürü kendi sıradaki parçasını yükler. Kartta ölçülen kurallar:
 *   - Bir çekirdek hesap yaparken AYNI çekirdeğe parça yüklenmez (C7x donuyor): çekirdeğin tek iş parçacığı olduğu için olamaz.
 *   - Bir parça silinince C7x'in ara bellek işaretçisi BAŞA dönüyor: sonraki yükleme en başta duran parçanın üstüne yazılır. Bu yüzden
 *     başta hep değişen parçanın yeri durur: açılışta önce değişenlerin en büyüğü (yer tutucu) yüklenir, sonra kalıcılar, sonra yer
 *     tutucu bırakılıp ilk değişen parça yüklenir. Kartta denendi: kalıcı başta olursa sonucu bozuluyor, kapanış da donuyor.
 *
 * Derleme (kartta): gcc -O3 -mcpu=cortex-a53 -ffast-math -shared -fPIC -I/usr/include/arm-tidl/rt/inc -o c7x_zincir.so c7x_zincir.c -lvx_tidl_rt -ltivision_apps -lpthread -lm
 * sam3_canli.py ctypes ile kullanır.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <itidl_rt.h>

#define MAX_STEPS 96
#define MAX_RUNS 8
#define MAX_INPUTS 6

int appInit(void);
int appDeInit(void);

/* c7x_havuz.so önceden yüklendiyse kullanılır, yoksa çağrılar boş geçer */
extern void havuz_ac(const void *net, unsigned size) __attribute__((weak));
extern void havuz_doldu(void) __attribute__((weak));
extern void havuz_kapat(void) __attribute__((weak));
extern void havuz_sinir(unsigned bytes) __attribute__((weak));

/* C7x ile ortak bellek 512 MB'dır. Havuza, veri tamponları ve kalıcı parçalardan artan yer verilir; RESERVE kurulum sırasında TIDL'in geçici
 * ayırdığı giriş/çıkış tamponları içindir (sınıra dayanınca kurulum -1128 ile kesiliyor ve kart yeniden başlatılmalı oluyordu) */
#define SHARED_TOTAL 530000000L
#define RESERVE 75000000L
static long buffer_bytes;

typedef struct { int inputs; char names[MAX_INPUTS][32]; void *in[MAX_INPUTS]; void *out; long size; } Run;
typedef struct {
    int core, resident, runs, loaded;            /* core: 0 ya da 1; resident: 1 kare aralarında bırakılmaz, 2 değişen parçaların yer tutucusu */
    void *net, *io, *handle;
    long net_size, io_size;
    Run run[MAX_RUNS];
    int rows; long width; int *order; char *from, *to;      /* sıralama adımı (rows > 0): C7x kullanılmaz, satırlar yer değiştirir */
    struct Glue *glue;                           /* çözücü katmanları arası ARM hesabı (varsa) */
    double run_ms, load_ms, wait_ms;
} Step;

/* Çözücünün iki katmanı arasında ARM'da yapılanlar (cozucu_bloklari.py'deki glue_* ile aynı): kutular güncellenir, yeni kutuların
 * sinüs kodu ve hücrelere göreli eğimi hesaplanır. Sorgu 0, varlık belirtecidir: kutusu yoktur. */
typedef struct Glue {
    int prompts, queries, rows, columns, hidden, heads;
    const float *place_y, *place_x, *table[2];                           /* [0] dikey, [1] yatay eksenin eğim tablosu */
    float *from, *boxes_in, *boxes_out, *states, *code, *slope;          /* from: [istem, 1+sorgu, 260] */
} Glue;

static Step steps[MAX_STEPS];
static int step_count, progress, failed, stopping, ready_count, closed_count;
static long frame;                                /* istenen kare sayısı; iş parçacıkları buna yetişmeye çalışır */
static pthread_t threads[2];
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t changed;
static int started;

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }

static int moves(const Step *step) { return !step->rows && !step->glue; }      /* C7x'e yüklenen bir parça mı? */

static int32_t say(const char *format, va_list arg) { return vfprintf(stderr, format, arg); }

static void *slurp(const char *path, long *size) {
    FILE *file = fopen(path, "rb");
    if (!file) return NULL;
    fseek(file, 0, SEEK_END); *size = ftell(file); rewind(file);
    void *data = malloc(*size);
    if (data && fread(data, 1, *size, file) != (size_t)*size) { free(data); data = NULL; }
    fclose(file);
    return data;
}

static int load(Step *step) {
    if (step->loaded || !moves(step)) return 0;
    double began = now();
    sTIDLRT_Params_t prms;
    TIDLRT_setParamsDefault(&prms);
    prms.netPtr = step->net; prms.ioBufDescPtr = step->io;
    prms.net_capacity = step->net_size; prms.io_capacity = step->io_size;
    prms.coreNum = step->core + 1; prms.TIDLVprintf = say;
    /* TIDL'in kendi giriş/çıkış tamponları hemen bırakılır: biz ortak bellek veriyoruz. Bırakılmazsa parça başına ~9 MB sızıyor ve
       512 MB'lık ortak bellek ikinci karede doluyordu */
    prms.releaseIOTensorsAtCreate = 1;
    if (havuz_ac && step->resident != 1) havuz_ac(step->net, step->net_size);      /* kalıcılar bir kez yüklenir: havuza gerek yok */
    int status = TIDLRT_create(&prms, &step->handle);
    if (havuz_ac) { if (!status) havuz_doldu(); havuz_kapat(); }
    step->loaded = status == 0;
    step->load_ms = now() - began;
    return status;
}

static void unload(Step *step) {
    if (step->loaded) TIDLRT_delete(step->handle);
    step->loaded = 0;
}

/* Kutuya göreli eğim SAM3'te küçük bir ağdır (2 girdi -> 256 -> 8 kafa). Yalnız iki girdisi olduğu için açılışta GRID x GRID'lik tabloya
 * dökülür, kullanırken dört komşu arasında doğrusal geçiş yapılır: 65 ms yerine birkaç ms, fark 8 kafanın hepsinde ihmal edilir boyda. */
#define GRID 160
#define SPAN 1.2f                                /* girdiler -1,2..1,2 aralığında: log2(8*1,1+1)/3 = 1,1 */
static const float *slope_table(const float *w1, const float *b1, const float *w2, const float *b2, int hidden, int heads) {
    float *table = malloc((long)GRID * GRID * heads * sizeof(float)), unit_value[512], *out = table;
    for (int row = 0; row < GRID; row++)
        for (int column = 0; column < GRID; column++, out += heads) {
            float first = -SPAN + 2 * SPAN * row / (GRID - 1), second = -SPAN + 2 * SPAN * column / (GRID - 1);
            for (int unit = 0; unit < hidden; unit++) { float value = w1[2 * unit] * first + w1[2 * unit + 1] * second + b1[unit]; unit_value[unit] = value > 0 ? value : 0; }
            for (int head = 0; head < heads; head++) { float sum = b2[head]; for (int unit = 0; unit < hidden; unit++) sum += w2[head * hidden + unit] * unit_value[unit]; out[head] = sum; }
        }
    return table;
}

static inline float table_place(float distance) {
    float value = copysignf(log2f(fabsf(8 * distance) + 1) / 3, distance), place = (value + SPAN) * ((GRID - 1) / (2 * SPAN));
    return place < 0 ? 0 : place > GRID - 1.001f ? GRID - 1.001f : place;
}

/* Bir eksenin eğimi: [kafa][hücre][sorgu] */
static void glue_axis(const Glue *g, int axis, const float *place, int count, const float *low, const float *high, float *result) {
    for (int at = 0; at < count; at++)
        for (int query = 0; query < g->queries; query++) {
            float first = table_place(place[at] - low[query]), second = table_place(place[at] - high[query]);
            int row = (int)first, column = (int)second; first -= row; second -= column;
            const float *a = g->table[axis] + ((long)row * GRID + column) * g->heads, *b = a + g->heads, *c = a + (long)GRID * g->heads, *d = c + g->heads;
            float wa = (1 - first) * (1 - second), wb = (1 - first) * second, wc = first * (1 - second), wd = first * second;
            for (int head = 0; head < g->heads; head++) result[((long)head * count + at) * g->queries + query] = wa * a[head] + wb * b[head] + wc * c[head] + wd * d[head];
        }
}

static void top_to_zero(float *table, int heads, int count, int queries) {      /* [kafa][hücre][sorgu]: hücreler boyunca en büyüğü çıkarır */
    for (int head = 0; head < heads; head++, table += (long)count * queries) {
        float top[256];
        memcpy(top, table, queries * sizeof(float));
        for (int at = 1; at < count; at++) for (int query = 0; query < queries; query++) { float value = table[at * queries + query]; top[query] = value > top[query] ? value : top[query]; }
        for (int at = 0; at < count; at++) for (int query = 0; query < queries; query++) table[at * queries + query] -= top[query];
    }
}

static void glue_run(const Glue *g) {
    int tokens = g->queries + 1, cells = g->rows * g->columns;
    float scale[64], low[2][512], high[2][512];
    static __thread float tall[8 * 128 * 256], wide[8 * 128 * 256];
    for (int step = 0; step < 64; step++) scale[step] = 2 * (float)M_PI / powf(10000, step / 64.0f);
    for (int prompt = 0; prompt < g->prompts; prompt++) {
        const float *from = g->from + (long)prompt * tokens * 260, *before = g->boxes_in + prompt * g->queries * 4;
        float *after = g->boxes_out + prompt * g->queries * 4;
        for (int query = 0; query < g->queries; query++)
            for (int side = 0; side < 4; side++) {
                float box = before[query * 4 + side], low = box > 1e-3f ? box : 1e-3f, high = 1 - box > 1e-3f ? 1 - box : 1e-3f;
                after[query * 4 + side] = 1 / (1 + expf(-(from[(query + 1) * 260 + 256 + side] + logf(low / high))));
            }
        if (!g->states) continue;                                        /* son katman: yalnız kutular gerekir */
        float *states = g->states + (long)prompt * tokens * 256, *code = g->code + (long)prompt * tokens * 512, *slope = g->slope + (long)prompt * g->heads * cells * tokens;
        for (int token = 0; token < tokens; token++) memcpy(states + token * 256, from + token * 260, 256 * sizeof(float));
        memset(code, 0, 512 * sizeof(float));
        for (int query = 0; query < g->queries; query++) {
            const float *box = after + query * 4, order[4] = {box[1], box[0], box[2], box[3]};
            float *line = code + (query + 1) * 512;
            for (int side = 0; side < 4; side++) for (int step = 0; step < 64; step++) sincosf(order[side] * scale[step], line + side * 128 + 2 * step, line + side * 128 + 2 * step + 1);
            for (int axis = 0; axis < 2; axis++) { low[axis][query] = box[1 - axis] - box[3 - axis] / 2; high[axis][query] = box[1 - axis] + box[3 - axis] / 2; }
        }
        glue_axis(g, 0, g->place_y, g->rows, low[0], high[0], tall);
        glue_axis(g, 1, g->place_x, g->columns, low[1], high[1], wide);
        /* Softmax sabit kaymadan etkilenmez: her sorgunun en büyüğü 0'a çekilir, -30'un altı kesilir. Aralık daralınca 16 bit hassas kalır */
        top_to_zero(tall, g->heads, g->rows, g->queries); top_to_zero(wide, g->heads, g->columns, g->queries);
        for (int head = 0; head < g->heads; head++)
            for (int row = 0; row < g->rows; row++) {
                const float *base = tall + ((long)head * g->rows + row) * g->queries;
                for (int column = 0; column < g->columns; column++, slope += tokens) {
                    const float *side = wide + ((long)head * g->columns + column) * g->queries;
                    slope[0] = 0;
                    for (int query = 0; query < g->queries; query++) { float sum = base[query] + side[query]; slope[query + 1] = sum > -30.0f ? sum : -30.0f; }
                }
            }
    }
}

static int execute(Step *step) {
    double began = now();
    int status = 0;
    if (step->glue) glue_run(step->glue);
    if (step->rows)
        for (int row = 0; row < step->rows; row++) memcpy(step->to + row * step->width, step->from + step->order[row] * step->width, step->width);
    for (int index = 0; index < step->runs && !status; index++) {
        Run *run = &step->run[index];
        sTIDLRT_Tensor_t tensors[MAX_INPUTS + 1], *in[MAX_INPUTS], *out[1];
        for (int place = 0; place <= run->inputs; place++) {
            sTIDLRT_Tensor_t *tensor = &tensors[place];
            TIDLRT_setTensorDefault(tensor);
            tensor->elementType = TIDLRT_Float32; tensor->layout = TIDLRT_LT_NCHW; tensor->memType = TIDLRT_MEM_SHARED;
            strcpy((char *)tensor->name, place < run->inputs ? run->names[place] : "cikti");
            tensor->ptr = place < run->inputs ? run->in[place] : run->out;
            if (place < run->inputs) in[place] = tensor; else out[0] = tensor;
        }
        status = TIDLRT_invoke(step->handle, in, out);
    }
    step->run_ms = now() - began;
    return status;
}

/* SAM3_DOKUM=klasör: her adımın çıktısını dosyaya yazar (iki düzenin aynı sonucu verdiğini denetlemek için) */
static void dump(int index) {
    const char *folder = getenv("SAM3_DOKUM"); char path[512];
    if (!folder || !steps[index].runs) return;
    snprintf(path, sizeof path, "%s/%02d.bin", folder, index);
    FILE *file = fopen(path, "wb"); if (!file) return;
    for (int place = 0; place < steps[index].runs; place++) fwrite(steps[index].run[place].out, 1, steps[index].run[place].size, file);
    fclose(file);
}

static void fail(int code) { pthread_mutex_lock(&lock); if (!failed) failed = code; pthread_cond_broadcast(&changed); pthread_mutex_unlock(&lock); }

static void *worker(void *arg) {
    int core = (int)(long)arg, mine[MAX_STEPS], count = 0;
    for (int index = 0; index < step_count; index++) if (steps[index].core == core) mine[count++] = index;
    int holder = -1;
    for (int place = 0; place < count; place++) if (steps[mine[place]].resident == 2) { holder = mine[place]; if (load(&steps[holder])) { fail(100 + holder); goto done; } }
    for (int place = 0; place < count; place++) if (steps[mine[place]].resident == 1 && load(&steps[mine[place]])) { fail(100 + mine[place]); goto done; }
    if (holder >= 0) { unload(&steps[holder]); steps[holder].resident = 0; }
    for (int place = 0; place < count; place++) if (!steps[mine[place]].resident && moves(&steps[mine[place]])) { if (load(&steps[mine[place]])) { fail(100 + mine[place]); goto done; } break; }
    pthread_mutex_lock(&lock); ready_count++; pthread_cond_broadcast(&changed); pthread_mutex_unlock(&lock);
    for (long served = 1; ; served++) {
        for (int place = 0; place < count; place++) {
            Step *step = &steps[mine[place]];
            double began = now();
            pthread_mutex_lock(&lock);
            while (!stopping && !failed && !(frame >= served && progress == mine[place])) pthread_cond_wait(&changed, &lock);
            int leave = stopping || failed;
            pthread_mutex_unlock(&lock);
            if (leave) goto done;
            step->wait_ms = now() - began;
            if (load(step)) { fail(100 + mine[place]); goto done; }
            if (execute(step)) { fail(200 + mine[place]); goto done; }
            dump(mine[place]);
            pthread_mutex_lock(&lock); progress++; pthread_cond_broadcast(&changed); pthread_mutex_unlock(&lock);
            if (step->resident || !moves(step)) continue;
            int next = place;                                /* çekirdeğin sıradaki değişen parçası (son parçadan sonra başa döner) */
            do next = (next + 1) % count; while (steps[mine[next]].resident || !moves(&steps[mine[next]]));
            if (next == place) continue;                     /* tek değişen parça: yüklü kalabilir */
            unload(step);
            if (load(&steps[mine[next]])) { fail(100 + mine[next]); goto done; }
        }
    }
done:
    /* Çekirdekler sırayla kapanır: ikisi aynı anda parça bırakınca bir kez donma görüldü */
    pthread_mutex_lock(&lock); while (closed_count != core) pthread_cond_wait(&changed, &lock); pthread_mutex_unlock(&lock);
    /* Önce değişen parça, sonra kalıcılar ters sırayla bırakılır (başka sıra C7x'i donduruyor) */
    for (int place = 0; place < count; place++) if (!steps[mine[place]].resident) unload(&steps[mine[place]]);
    for (int place = count - 1; place >= 0; place--) unload(&steps[mine[place]]);
    pthread_mutex_lock(&lock); closed_count++; pthread_cond_broadcast(&changed); pthread_mutex_unlock(&lock);
    return NULL;
}

/* ---- Python'dan çağrılanlar: 0 = tamam ---- */
int zincir_ac(void) {
    pthread_condattr_t attr;
    pthread_condattr_init(&attr); pthread_condattr_setclock(&attr, CLOCK_MONOTONIC); pthread_cond_init(&changed, &attr);
    return appInit();
}

void *zincir_bellek(long size) { void *p = TIDLRT_allocSharedMem(128, (int32_t)size); if (p) { memset(p, 0, size); buffer_bytes += size; } return p; }

int zincir_adim(const char *folder, int core, int resident) {
    char path[1024];
    if (step_count == MAX_STEPS) return -1;
    Step *step = &steps[step_count];
    step->core = core; step->resident = resident;
    snprintf(path, sizeof path, "%s/subgraph_0_tidl_net.bin", folder); step->net = slurp(path, &step->net_size);
    snprintf(path, sizeof path, "%s/subgraph_0_tidl_io_1.bin", folder); step->io = slurp(path, &step->io_size);
    return step->net && step->io ? step_count++ : -1;
}

/* Ara hesabı tek başına çalıştırır (numpy başvurusuyla karşılaştırma için) */
void zincir_ara_dene(int index) { glue_run(steps[index].glue); }

int zincir_kosu(int index, int inputs, const char **names, void **in, void *out, long size) {
    Step *step = &steps[index];
    if (step->runs == MAX_RUNS || inputs > MAX_INPUTS) return -1;
    Run *run = &step->run[step->runs++];
    run->inputs = inputs; run->out = out; run->size = size;
    for (int place = 0; place < inputs; place++) { snprintf(run->names[place], sizeof run->names[place], "%s", names[place]); run->in[place] = in[place]; }
    return 0;
}

int zincir_sirala(int core, int rows, long width, const int *order, void *from, void *to) {
    if (step_count == MAX_STEPS) return -1;
    Step *step = &steps[step_count];
    step->core = core; step->rows = rows; step->width = width; step->from = from; step->to = to;
    step->order = malloc(rows * sizeof(int)); memcpy(step->order, order, rows * sizeof(int));
    return step_count++;
}

/* sizes: istem, sorgu, satır, sütun, gizli, kafa. arrays: yer_y, yer_x, w1y, b1y, w2y, b2y, w1x, b1x, w2x, b2x, from, kutu_giriş, kutu_çıkış, sorgular, kod, eğim */
int zincir_ara(int core, const int *sizes, void **arrays) {
    if (step_count == MAX_STEPS || sizes[1] > 255 || sizes[2] > 128 || sizes[3] > 128 || sizes[4] > 512 || sizes[5] > 8) return -1;
    Glue *g = calloc(1, sizeof *g); float **a = (float **)arrays;
    g->prompts = sizes[0]; g->queries = sizes[1]; g->rows = sizes[2]; g->columns = sizes[3]; g->hidden = sizes[4]; g->heads = sizes[5];
    g->place_y = a[0]; g->place_x = a[1];
    static const float *ready[2];                /* ağ bütün katmanlarda aynıdır: tablo bir kez hesaplanır */
    for (int axis = 0; axis < 2; axis++) {
        if (!ready[axis]) ready[axis] = slope_table(a[2 + 4 * axis], a[3 + 4 * axis], a[4 + 4 * axis], a[5 + 4 * axis], g->hidden, g->heads);
        g->table[axis] = ready[axis];
    }
    g->from = a[10]; g->boxes_in = a[11]; g->boxes_out = a[12]; g->states = a[13]; g->code = a[14]; g->slope = a[15];
    steps[step_count].core = core; steps[step_count].glue = g;
    return step_count++;
}

static int wait_for(int (*reached)(void), double seconds) {
    struct timespec until; clock_gettime(CLOCK_MONOTONIC, &until);
    until.tv_sec += (long)seconds;
    while (!failed && !reached()) if (pthread_cond_timedwait(&changed, &lock, &until) == ETIMEDOUT) return -ETIMEDOUT;
    return failed;
}
static int both_ready(void) { return ready_count == 2; }
static int all_done(void) { return progress == step_count; }

int zincir_basla(double seconds) {
    if (havuz_sinir) {
        long left = SHARED_TOTAL - RESERVE - buffer_bytes;
        for (int index = 0; index < step_count; index++) if (steps[index].resident == 1) left -= steps[index].net_size;
        havuz_sinir(left > 0 ? (unsigned)left : 0);
    }
    for (long core = 0; core < 2; core++) if (pthread_create(&threads[core], NULL, worker, (void *)core)) return -1;
    started = 1;
    pthread_mutex_lock(&lock); int status = wait_for(both_ready, seconds); pthread_mutex_unlock(&lock);
    return status;
}

/* Bir kareyi baştan sona çalıştırır. 100+n: n. adım yüklenemedi, 200+n: çalışmadı, -ETIMEDOUT: C7x yanıt vermiyor */
int zincir_calistir(double seconds) {
    pthread_mutex_lock(&lock);
    progress = 0; frame++; pthread_cond_broadcast(&changed);
    int status = wait_for(all_done, seconds);
    pthread_mutex_unlock(&lock);
    return status;
}

void zincir_sure(int index, double *run, double *load_time, double *wait) { *run = steps[index].run_ms; *load_time = steps[index].load_ms; *wait = steps[index].wait_ms; }

void zincir_kapat(void) {
    pthread_mutex_lock(&lock); stopping = 1; pthread_cond_broadcast(&changed); pthread_mutex_unlock(&lock);
    if (started) for (int core = 0; core < 2; core++) pthread_join(threads[core], NULL);
    started = 0;
    appDeInit();
}
