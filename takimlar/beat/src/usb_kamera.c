/* dosya: usb_kamera.c — v3 (kopunca yeniden açılabilir, hata kodu bildirir): USB kamerayı çekirdek sürücüsü (uvcvideo) OLMADAN okur
 *
 * Neden: T3'ün Minimal imajında uvcvideo modülü yok, /dev/video oluşmuyor. Burada kamerayla Linux'un usbfs arayüzü üzerinden
 * doğrudan konuşulur (UVC 1.x, MJPEG, eşzamanlı aktarım). Modül kurulursa bu dosyaya gerek kalmaz; sam3_canli.py önce /dev/video'ya bakar.
 *
 * Derleme (kartta): gcc -O2 -shared -fPIC -o usb_kamera.so usb_kamera.c -lpthread -ljpeg          root yetkisi ister
 */
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <time.h>
#include <unistd.h>
#include <linux/usbdevice_fs.h>
#include <setjmp.h>
#include <jpeglib.h>

#define URBS 10
#define PACKETS 32
#define FRAME_MAX (4 * 1024 * 1024)

static int device = -1, interface_number, running, broken;
static struct usbdevfs_urb *urbs[URBS];
static pthread_t reader;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t arrived = PTHREAD_COND_INITIALIZER;
static unsigned char *building, *latest;
static int building_size, latest_size, spoiled;
static int failed_at;                                             /* broken hangi çağrıda oluştu: 1 toplama, 2 gönderme */
static long sequence, lost, errors[4], late, dropped_bytes, retries;        /* errors: paket hatası türleri (EXDEV, EPROTO/EILSEQ, EOVERFLOW, öteki) */
static double building_time, latest_time;
static char place[256];                                           /* kameranın /sys/bus/usb/devices altındaki adı */

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec / 1e9; }

static int number_in(const char *folder, const char *name) {
    char path[512]; int value = -1;
    snprintf(path, sizeof path, "/sys/bus/usb/devices/%s/%s", folder, name);
    FILE *file = fopen(path, "r");
    if (file) { if (fscanf(file, "%d", &value) != 1) value = -1; fclose(file); }
    return value;
}

/* Tanımlardan MJPEG biçimini, istenen boyu ve eşzamanlı uç noktaları bulur. Bulursa 1 döner */
typedef struct { int interface, format, frame, endpoint, alts, alt[16], bytes[16]; } Plan;
static int read_plan(const char *folder, int width, int height, Plan *plan) {
    unsigned char data[8192]; char path[512];
    snprintf(path, sizeof path, "/sys/bus/usb/devices/%s/descriptors", folder);
    int fd = open(path, O_RDONLY); if (fd < 0) return 0;
    int size = read(fd, data, sizeof data), streaming = 0, current = -1, alt = 0, format = 0; close(fd);
    memset(plan, 0, sizeof *plan); plan->interface = -1;
    for (int at = 0; at + 2 <= size && data[at] >= 2; at += data[at]) {
        unsigned char *d = data + at;
        if (d[1] == 4) { streaming = d[5] == 14 && d[6] == 2; current = d[2]; alt = d[3]; if (streaming && plan->interface < 0) plan->interface = current; }
        if (!streaming || current != plan->interface) continue;
        if (d[1] == 0x24 && d[2] == 6) format = d[3];                                   /* VS_FORMAT_MJPEG */
        if (d[1] == 0x24 && d[2] == 7 && (d[5] | d[6] << 8) == width && (d[7] | d[8] << 8) == height) { plan->format = format; plan->frame = d[3]; }
        if (d[1] == 5 && (d[3] & 3) == 1 && plan->alts < 16) {
            int packet = d[4] | d[5] << 8;
            plan->endpoint = d[2]; plan->alt[plan->alts] = alt; plan->bytes[plan->alts++] = (packet & 0x7ff) * (1 + (packet >> 11 & 3));
        }
    }
    return plan->interface >= 0 && plan->format && plan->frame && plan->alts;
}

static int control(int type, int request, int selector, unsigned char *data, int size) {
    struct usbdevfs_ctrltransfer transfer = {type, request, selector << 8, interface_number, size, 2000, data};
    return ioctl(device, USBDEVFS_CONTROL, &transfer);
}

static void finish_frame(void) {
    if (building_size > 4 && !spoiled && building[0] == 0xff && building[1] == 0xd8) {
        pthread_mutex_lock(&lock);
        unsigned char *swap = latest; latest = building; building = swap;
        latest_size = building_size; latest_time = building_time; sequence++;
        pthread_cond_broadcast(&arrived); pthread_mutex_unlock(&lock);
    } else if (building_size) lost++;
    building_size = spoiled = 0;
}

static void *read_loop(void *unused) {
    int last_id = -1; (void)unused;
    double last = now();
    while (running) {
        struct usbdevfs_urb *urb = NULL;
        if (ioctl(device, USBDEVFS_REAPURB, &urb) < 0) { if (errno == EINTR) continue; broken = errno; failed_at = 1; break; }
        double moment = now(); if (moment - last > 0.02) late++; last = moment;
        unsigned char *packet = urb->buffer;
        for (int index = 0; index < urb->number_of_packets; index++, packet += urb->iso_frame_desc[index - 1].length) {
            int size = urb->iso_frame_desc[index].actual_length;
            int status = -(int)urb->iso_frame_desc[index].status;
            /* EXDEV: C7x belleği yoğun kullanırken USB denetleyicisi bu 125 us'lik yuvayı kaçırmış. Kamera o an sorgulanmadığı için veri kaybolmaz,
             * çoğunlukla sonraki pakette gelir: kare burada atılmaz (atınca yük altında 10 yerine 1-2 kare/sn kalıyordu).
             * Karelerin ~%5'inde veri gerçekten eksik; onu jpeg_coz çözerken anlar. Öteki hatalar kareyi bozar. */
            if (status) { errors[status == EXDEV ? 0 : status == EPROTO || status == EILSEQ ? 1 : status == EOVERFLOW ? 2 : 3]++; if (status != EXDEV) spoiled = 1; continue; }
            if (size < 2 || packet[0] < 2 || packet[0] > size) continue;
            int id = packet[1] & 1, header = packet[0];
            if (id != last_id && last_id >= 0 && building_size) finish_frame();       /* kare numarası değişti: önceki bitti */
            last_id = id;
            if (packet[1] & 0x40) { spoiled = 1; dropped_bytes++; }
            if (!building_size) building_time = now();
            if (building_size + size - header > FRAME_MAX) spoiled = 1;
            else { memcpy(building + building_size, packet + header, size - header); building_size += size - header; }
            if (packet[1] & 2) finish_frame();
        }
        if (!running) break;
        for (int index = 0; index < urb->number_of_packets; index++) { urb->iso_frame_desc[index].actual_length = 0; urb->iso_frame_desc[index].status = 0; }
        /* Çekirdek her gönderimde ~100 KB bitişik bellek ister; model yüklenirken bu bir an bulunamayabilir. Kopma değildir: yeniden denenir */
        int failed = ioctl(device, USBDEVFS_SUBMITURB, urb) < 0;
        for (int attempt = 0; failed && running && (errno == ENOMEM || errno == EAGAIN || errno == EINTR) && attempt < 500; attempt++) {
            retries++; usleep(2000); failed = ioctl(device, USBDEVFS_SUBMITURB, urb) < 0;
        }
        if (failed) { broken = errno; failed_at = 2; break; }
    }
    pthread_mutex_lock(&lock); pthread_cond_broadcast(&arrived); pthread_mutex_unlock(&lock);
    return NULL;
}

static int start_camera(int width, int height) {
    DIR *folder = opendir("/sys/bus/usb/devices"); struct dirent *entry; Plan plan; char found[256] = ""; int camera = 0;
    while (folder && (entry = readdir(folder))) {
        if (entry->d_name[0] == '.' || strchr(entry->d_name, ':')) continue;
        Plan trial; int usable = read_plan(entry->d_name, width, height, &trial);
        if (trial.interface >= 0) camera = 1;
        if (usable) { plan = trial; snprintf(found, sizeof found, "%s", entry->d_name); break; }
    }
    if (folder) closedir(folder);
    if (!found[0]) return camera ? -2 : -1;
    char path[64]; snprintf(path, sizeof path, "/dev/bus/usb/%03d/%03d", number_in(found, "busnum"), number_in(found, "devnum"));
    snprintf(place, sizeof place, "%s", found);
    device = open(path, O_RDWR | O_CLOEXEC); if (device < 0) return -3;
    interface_number = plan.interface; broken = failed_at = building_size = spoiled = 0;
    struct usbdevfs_ioctl detach = {interface_number, USBDEVFS_DISCONNECT, NULL}; ioctl(device, USBDEVFS_IOCTL, &detach);
    if (ioctl(device, USBDEVFS_CLAIMINTERFACE, &interface_number) < 0) return -3;
    struct usbdevfs_setinterface setting = {interface_number, 0}; ioctl(device, USBDEVFS_SETINTERFACE, &setting);
    unsigned char probe[26] = {1, 0, plan.format, plan.frame}; uint32_t interval = 333333; memcpy(probe + 4, &interval, 4);
    if (control(0x21, 0x01, 1, probe, 26) < 0 || control(0xa1, 0x81, 1, probe, 26) < 0 || control(0x21, 0x01, 2, probe, 26) < 0) return -4;
    uint32_t payload; memcpy(&payload, probe + 22, 4);
    int best = -1, widest = 0;
    for (int index = 0; index < plan.alts; index++) {
        if (plan.bytes[index] > plan.bytes[widest]) widest = index;
        if (plan.bytes[index] >= (int)payload && (best < 0 || plan.bytes[index] < plan.bytes[best])) best = index;
    }
    if (best < 0) best = widest;
    setting.altsetting = plan.alt[best];
    if (ioctl(device, USBDEVFS_SETINTERFACE, &setting) < 0) return -4;
    building = malloc(FRAME_MAX); latest = malloc(FRAME_MAX); running = 1;
    for (int index = 0; index < URBS; index++) {
        struct usbdevfs_urb *urb = urbs[index] = calloc(1, sizeof *urb + PACKETS * sizeof(struct usbdevfs_iso_packet_desc));
        urb->type = USBDEVFS_URB_TYPE_ISO; urb->flags = USBDEVFS_URB_ISO_ASAP; urb->endpoint = plan.endpoint;
        urb->number_of_packets = PACKETS; urb->buffer_length = PACKETS * plan.bytes[best]; urb->buffer = malloc(urb->buffer_length);
        for (int packet = 0; packet < PACKETS; packet++) urb->iso_frame_desc[packet].length = plan.bytes[best];
        if (ioctl(device, USBDEVFS_SUBMITURB, urb) < 0) { if (!index) return -5; break; }
    }
    return pthread_create(&reader, NULL, read_loop, NULL) ? -5 : 0;
}

static void release(void) {
    if (device >= 0) close(device);                      /* kapanınca çekirdek bekleyen aktarımları iptal eder, sonra bellek bırakılabilir */
    device = -1;
    for (int index = 0; index < URBS; index++) if (urbs[index]) { free(urbs[index]->buffer); free(urbs[index]); urbs[index] = NULL; }
    pthread_mutex_lock(&lock); free(building); free(latest); building = latest = NULL; latest_size = 0; pthread_mutex_unlock(&lock);
}

/* 0: açıldı; -1: kamera yok; -2: bu boyda MJPEG yok; -3: izin yok; -4: kamera ayarı kabul etmedi; -5: aktarım başlamadı */
int kamera_ac(int width, int height) {
    int status = start_camera(width, height);
    if (status) release();
    return status;
}

/* En yeni JPEG karesini kopyalar; after'dan yenisi yoksa en çok seconds bekler. Boyut döner (0: yeni kare yok, -1: kamera koptu) */
int kamera_kare(unsigned char *target, int capacity, long after, double seconds, long *number, double *moment) {
    struct timespec until; clock_gettime(CLOCK_REALTIME, &until);
    long extra = until.tv_nsec + (long)(seconds * 1e9); until.tv_sec += extra / 1000000000; until.tv_nsec = extra % 1000000000;
    pthread_mutex_lock(&lock);
    while ((sequence <= after || !latest_size) && !broken) if (pthread_cond_timedwait(&arrived, &lock, &until) == ETIMEDOUT) break;
    int size = broken ? -1 : sequence > after && latest_size <= capacity ? latest_size : 0;
    if (size > 0) { memcpy(target, latest, size); *number = sequence; *moment = latest_time; }
    pthread_mutex_unlock(&lock);
    return size;
}

/* Aktarım neden durdu: errno + 1000 x (1 toplama, 2 gönderme); 0: durmadı. Yeniden gönderme sayısı ayrı */
int kamera_hata(void) { return broken ? failed_at * 1000 + broken : 0; }
long kamera_yeniden(void) { return retries; }

/* Kamerayı USB'den söküp takmış gibi sıfırlar (kapalıyken çağrılır). 0: oldu */
int kamera_sifirla(void) {
    char path[64]; int bus = number_in(place, "busnum"), number = number_in(place, "devnum");
    if (!place[0] || bus < 0 || number < 0) return -1;
    snprintf(path, sizeof path, "/dev/bus/usb/%03d/%03d", bus, number);
    int handle = open(path, O_RDWR | O_CLOEXEC); if (handle < 0) return -1;
    int status = ioctl(handle, USBDEVFS_RESET, NULL); close(handle);
    return status < 0 ? -errno : 0;
}

/* Tanı (7 sayı): bozuk kare, EXDEV, EPROTO, EOVERFLOW, öteki paket hataları, kameranın kendi bildirdiği hata, geç toplama */
void kamera_sayac(long *out) { out[0] = lost; for (int kind = 0; kind < 4; kind++) out[1 + kind] = errors[kind]; out[5] = dropped_bytes; out[6] = late; }

void kamera_kapat(void) {
    if (device < 0) return;
    running = 0;
    for (int index = 0; index < URBS; index++) if (urbs[index]) ioctl(device, USBDEVFS_DISCARDURB, urbs[index]);
    pthread_join(reader, NULL);
    struct usbdevfs_setinterface setting = {interface_number, 0}; ioctl(device, USBDEVFS_SETINTERFACE, &setting);
    ioctl(device, USBDEVFS_RELEASEINTERFACE, &interface_number);
    release();
}

/* ---- JPEG çözme ---- */
typedef struct { struct jpeg_error_mgr base; jmp_buf escape; } JpegError;
static void jpeg_give_up(j_common_ptr info) { longjmp(((JpegError *)info->err)->escape, 1); }
static void jpeg_quiet(j_common_ptr info) { (void)info; }

/* JPEG -> BGR. half: yarı boyda çözer. Döner: 0 sağlam; 1 ve üstü: veri eksik ya da bozuk (görüntünün altı hatalı); -1 çözülemedi.
 * cv2.imdecode eksik veriyi yalnız ekrana yazıyor, programa bildirmiyor; bu yüzden libjpeg doğrudan kullanılır. */
int jpeg_coz(const unsigned char *data, int size, int half, unsigned char *out, int capacity, int *width, int *height) {
    struct jpeg_decompress_struct info; JpegError error;
    info.err = jpeg_std_error(&error.base); error.base.error_exit = jpeg_give_up; error.base.output_message = jpeg_quiet;
    if (setjmp(error.escape)) { jpeg_destroy_decompress(&info); return -1; }
    jpeg_create_decompress(&info);
    jpeg_mem_src(&info, (unsigned char *)data, size);
    jpeg_read_header(&info, TRUE);
    info.out_color_space = JCS_EXT_BGR; info.scale_num = 1; info.scale_denom = half ? 2 : 1;
    jpeg_start_decompress(&info);
    *width = info.output_width; *height = info.output_height;
    if ((long)*width * *height * 3 > capacity) { jpeg_destroy_decompress(&info); return -1; }
    while (info.output_scanline < info.output_height) { JSAMPROW row = out + (long)info.output_scanline * *width * 3; jpeg_read_scanlines(&info, &row, 1); }
    jpeg_finish_decompress(&info);
    int warnings = (int)error.base.num_warnings;
    jpeg_destroy_decompress(&info);
    return warnings;
}
