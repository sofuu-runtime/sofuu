/* ui_v2_host_smoke.c — headless gate for the shared v2 host used by
 * sofuu-macos/sofuu-ios (and the same `sofuu.ui` contract the desktop shell
 * and Android host use).
 *
 * Compiled against dist/libsofuu.dylib by scripts/check_ui_v2_host.sh. It
 * drives the exact embedded sequence `GpuUiMetalView` + `SofuuEngine` use:
 *
 *   session_new -> attach_runtime -> seed __v2 -> eval v2 bundle
 *   -> poll_draw_list -> a11y_json -> resize/remount -> a11y_json
 *   -> drain host queue -> resolve file.pick/mic/notify/models -> events
 *
 * No Metal device is needed: the bundle runs on the runtime and the host
 * polls the CPU-side DrawList, which is the part the macOS/iOS canvas owns.
 */
#include "sofuu_embed.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures = 0;

#define CHECK(cond, ...)                                                    \
    do {                                                                    \
        if (!(cond)) {                                                      \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);            \
            fprintf(stderr, __VA_ARGS__);                                   \
            fprintf(stderr, "\n");                                          \
            failures++;                                                     \
        }                                                                   \
    } while (0)

static char *slurp(const char *path) {
    FILE *f = fopen(path, "rb");
    if (f == NULL) {
        fprintf(stderr, "FAIL: cannot open %s\n", path);
        return NULL;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    long size = ftell(f);
    if (size < 0 || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return NULL;
    }
    char *buf = (char *)malloc((size_t)size + 1);
    if (buf == NULL) {
        fclose(f);
        return NULL;
    }
    size_t got = fread(buf, 1, (size_t)size, f);
    fclose(f);
    buf[got] = '\0';
    return buf;
}

/* Non-blocking eval is the path the Apple host uses after attach: it runs
 * the whole synchronous bundle and exactly one loop tick, so a mounted
 * 16 ms pump cannot turn the mount call into an until-idle wait. */
static int eval(SofuuRuntime *rt, const char *js) {
    char *out = NULL;
    int rc = sofuu_rt_eval_nb(rt, js, &out);
    sofuu_free(out);
    return rc == SOFUU_OK ? 1 : 0;
}

static int seed_and_mount(SofuuRuntime *rt, int width, int height, int top,
                          const char *workspace, int dark, const char *host,
                          const char *bundle) {
    char seed[1024];
    snprintf(seed, sizeof seed,
             "(function(){var g=globalThis;var v=g.__v2||(g.__v2={});"
             "v.w=%d;v.h=%d;v.top=%d;v.bottom=0;v.dark=%s;"
             "v.keyboard=false;v.keyboardHeight=0;v.workspace=\"%s\";"
             "v.host=\"%s\";v.hostBridge=\"queue\";return v;})()",
             width, height, top, dark ? "true" : "false", workspace, host);
    if (!eval(rt, seed)) return 0;
    return eval(rt, bundle);
}

static char *a11y(SofuuUiSession *ui) {
    char *json = NULL;
    if (sofuu_ui_a11y_json(ui, &json) != SOFUU_OK) return NULL;
    return json;
}

static int poll(SofuuUiSession *ui, int width, int height, SofuuUiDrawList *dl) {
    memset(dl, 0, sizeof *dl);
    return sofuu_ui_poll_draw_list(ui, 1.0f / 60.0f, (float)width, (float)height,
                                   2.0f, dl) == SOFUU_OK;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <macos-bundle.js> <ios-bundle.js>\n", argv[0]);
        return 2;
    }
    char *macos_bundle = slurp(argv[1]);
    char *ios_bundle = slurp(argv[2]);
    if (macos_bundle == NULL || ios_bundle == NULL) return 1;

    CHECK(sofuu_embed_abi_version() >= 2, "unexpected ABI version");

    SofuuRuntime *rt = sofuu_rt_new(NULL);
    if (rt == NULL) {
        fprintf(stderr, "FAIL: sofuu_rt_new returned NULL\n");
        return 1;
    }

    /* macOS wide window: the desktop layout (232 px sidebar) must win. */
    SofuuUiSession *ui = sofuu_ui_session_new(NULL, NULL);
    CHECK(ui != NULL, "session_new failed");
    if (ui != NULL) {
        CHECK(sofuu_ui_attach_runtime(rt, ui) == SOFUU_OK, "attach failed");
        char *out = NULL;
        CHECK(sofuu_rt_eval(rt, "sofuu.ui.isAttached()", &out) == SOFUU_OK &&
                  out != NULL && strstr(out, "true") != NULL,
              "sofuu.ui.isAttached() was not true");
        sofuu_free(out);

        CHECK(seed_and_mount(rt, 1280, 800, 44, "workspace", 0, "macos", macos_bundle),
              "macOS v2 bundle failed to mount");
        SofuuUiDrawList dl;
        CHECK(poll(ui, 1280, 800, &dl), "macOS poll failed");
        CHECK(dl.quad_count > 0 && dl.cmd_count > 0,
              "macOS v2 scene produced an empty DrawList");
        CHECK(dl.uniforms.viewport_size[0] == 1280.0f &&
                  dl.uniforms.viewport_size[1] == 800.0f,
              "macOS viewport uniform mismatch");

        char *tree = a11y(ui);
        CHECK(tree != NULL && strstr(tree, "desktop_nav_home") != NULL,
              "macOS a11y tree lost the desktop sidebar route");
        CHECK(tree != NULL && strstr(tree, "tb_menu") != NULL,
              "macOS a11y tree lost the route top bar");
        sofuu_free(tree);

        /* Window resize across the 820 px breakpoint: the same bundle must
         * fall back to the phone layout and keep the shared drawer route. */
        CHECK(seed_and_mount(rt, 480, 720, 44, "workspace", 0, "macos", macos_bundle),
              "macOS phone-width remount failed");
        CHECK(poll(ui, 480, 720, &dl), "macOS phone-width poll failed");
        CHECK(dl.quad_count > 0 && dl.cmd_count > 0,
              "macOS phone-width scene produced an empty DrawList");
        tree = a11y(ui);
        CHECK(tree != NULL && strstr(tree, "desktop_nav_home") == NULL,
              "desktop sidebar survived the 820 px breakpoint");
        CHECK(tree != NULL && strstr(tree, "tb_menu") != NULL,
              "phone-width v2 tree lost tb_menu");
        sofuu_free(tree);

        /* Dark theme remount uses the same `__v2` contract. */
        CHECK(seed_and_mount(rt, 390, 844, 24, "workspace", 1, "ios", ios_bundle),
              "dark v2 remount failed");
        CHECK(poll(ui, 390, 844, &dl), "dark poll failed");
        CHECK(dl.quad_count > 0 && dl.cmd_count > 0,
              "dark v2 scene produced an empty DrawList");
        CHECK(sofuu_ui_detach_runtime(rt) == SOFUU_OK, "detach failed");
        sofuu_ui_session_free(ui);
    }

    /* A fresh iOS session gets the phone bundle without the desktop shell. */
    ui = sofuu_ui_session_new(NULL, NULL);
    CHECK(ui != NULL, "iOS session_new failed");
    if (ui != NULL) {
        CHECK(sofuu_ui_attach_runtime(rt, ui) == SOFUU_OK, "iOS attach failed");
        CHECK(seed_and_mount(rt, 390, 844, 24, "workspace", 0, "ios", ios_bundle),
              "iOS v2 bundle failed to mount");
        SofuuUiDrawList dl;
        CHECK(poll(ui, 390, 844, &dl), "iOS poll failed");
        CHECK(dl.quad_count > 0 && dl.cmd_count > 0,
              "iOS v2 scene produced an empty DrawList");
        CHECK(dl.uniforms.viewport_size[0] == 390.0f &&
                  dl.uniforms.viewport_size[1] == 844.0f,
              "iOS viewport uniform mismatch");
        char *tree = a11y(ui);
        CHECK(tree != NULL && strstr(tree, "tb_menu") != NULL,
              "iOS a11y tree lost the phone top bar");
        CHECK(tree != NULL && strstr(tree, "desktop_nav_home") == NULL,
              "iOS bundle grew a desktop sidebar");
        sofuu_free(tree);
        CHECK(sofuu_ui_detach_runtime(rt) == SOFUU_OK, "iOS detach failed");
        sofuu_ui_session_free(ui);
    }

    /* ── Host-action bridge (macOS/iOS port) ───────────────────────
     *
     * The Apple host seeds `hostBridge="queue"`, drains the queue from
     * SofuuV2Host, and resolves through `__sofuu_host_resolve`. This block
     * runs that exact ABI: the requests are taken as JSON, every action is
     * answered with the envelope the native bridge returns, and the
     * screen-facing callbacks + `voice_amplitude` event must fire. */
    ui = sofuu_ui_session_new(NULL, NULL);
    CHECK(ui != NULL, "bridge session_new failed");
    if (ui != NULL) {
        CHECK(sofuu_ui_attach_runtime(rt, ui) == SOFUU_OK, "bridge attach failed");
        CHECK(seed_and_mount(rt, 390, 844, 24, "workspace", 0, "ios", ios_bundle),
              "bridge v2 bundle failed to mount");

        char *out = NULL;
        CHECK(sofuu_rt_eval(rt,
                  "(function(){var g=globalThis;"
                  "var T=g.__v2_test={available:!!(g.SofuuHost&&g.SofuuHost.available),"
                  "canonical:typeof g.__sofuu_host_invoke==='function',"
                  "alias:g.SofuuHost===g.SofuuAndroid,"
                  "done:{},take:[],level:null};"
                  "g.SofuuHost.on('voice_amplitude',function(p){T.level=p&&p.amplitude;});"
                  "['file.pick','mic.start','notify','models.listLocal',"
                  "'file.save','clipboard.set','clipboard.get','settings.get',"
                  "'settings.set','device.info','http.request','lan.request'].forEach(function(a){"
                  "g.SofuuHost.request(a,{},function(env){T.done[a]=env;});});"
                  "T.take=JSON.parse(g.__sofuu_host_take());"
                  "return T;})()", &out) == SOFUU_OK && out != NULL,
              "host-action queue probe failed");
        CHECK(out != NULL && strstr(out, "\"available\":true") != NULL,
              "SofuuHost.available was false on the Apple host");
        CHECK(out != NULL && strstr(out, "\"canonical\":true") != NULL,
              "canonical __sofuu_host_invoke was not installed");
        CHECK(out != NULL && strstr(out, "\"alias\":true") != NULL,
              "SofuuHost and SofuuAndroid diverged");
        CHECK(out != NULL && strstr(out, "\"action\":\"file.pick\"") != NULL,
              "file.pick never entered the host queue");
        CHECK(out != NULL && strstr(out, "\"action\":\"mic.start\"") != NULL,
              "mic.start never entered the host queue");
        CHECK(out != NULL && strstr(out, "\"action\":\"notify\"") != NULL,
              "notify never entered the host queue");
        CHECK(out != NULL && strstr(out, "\"action\":\"models.listLocal\"") != NULL,
              "models.listLocal never entered the host queue");
        CHECK(out != NULL && strstr(out, "\"action\":\"file.save\"") != NULL,
              "file.save never entered the host queue");
        CHECK(out != NULL && strstr(out, "\"action\":\"clipboard.set\"") != NULL,
              "clipboard.set never entered the host queue");
        CHECK(out != NULL && strstr(out, "\"action\":\"settings.get\"") != NULL,
              "settings.get never entered the host queue");
        CHECK(out != NULL && strstr(out, "\"action\":\"device.info\"") != NULL,
              "device.info never entered the host queue");
        CHECK(out != NULL && strstr(out, "\"action\":\"http.request\"") != NULL,
              "http.request never entered the host queue");
        CHECK(out != NULL && strstr(out, "\"action\":\"lan.request\"") != NULL,
              "lan.request never entered the host queue");
        CHECK(out != NULL && strstr(out, "\"id\":\"h") != NULL,
              "host queue entries lost their request ids");
        sofuu_free(out);

        out = NULL;
        CHECK(sofuu_rt_eval(rt,
                  "(function(){var g=globalThis,T=g.__v2_test;"
                  "var envs={"
                  "'file.pick':{ok:true,path:'/tmp/sofuu-test.gguf',name:'sofuu-test.gguf'},"
                  "'mic.start':{ok:true,format:'s16le',sampleRate:16000,channels:1,streaming:true},"
                  "'notify':{ok:true,delivered:true},"
                  "'models.listLocal':{ok:true,items:[{name:'sofuu-test.gguf',size:'1.2 GB',ctx:'8k'}]},"
                  "'file.save':{ok:true,path:'/tmp/sofuu-save.txt',name:'sofuu-save.txt',cancelled:false},"
                  "'clipboard.set':{ok:true,bytes:5},"
                  "'clipboard.get':{ok:true,text:'hello'},"
                  "'settings.get':{ok:true,settings:{theme:'dark'}},"
                  "'settings.set':{ok:true,count:1},"
                  "'device.info':{ok:true,model:'test-host',os:'macOS',arch:'arm64'},"
                  "'http.request':{ok:true,status:200,url:'https://example.test/state',body:'{}'},"
                  "'lan.request':{ok:false,code:'E_CAP_DENIED',message:'public host'}};"
                  "T.take.forEach(function(r){"
                  "g.__sofuu_host_resolve(r.id,JSON.stringify(envs[r.action]||{ok:false,code:'E_HOST_UNKNOWN'}));"
                  "});"
                  "g.__sofuu_host_event('voice_amplitude',JSON.stringify({amplitude:0.5}));"
                  "return {"
                  "file:!!(T.done['file.pick']&&T.done['file.pick'].ok&&T.done['file.pick'].name==='sofuu-test.gguf'),"
                  "mic:!!(T.done['mic.start']&&T.done['mic.start'].ok&&T.done['mic.start'].streaming===true),"
                  "notify:!!(T.done['notify']&&T.done['notify'].ok&&T.done['notify'].delivered===true),"
                  "models:!!(T.done['models.listLocal']&&T.done['models.listLocal'].ok&&"
                  "T.done['models.listLocal'].items&&T.done['models.listLocal'].items[0].name==='sofuu-test.gguf'),"
                  "save:!!(T.done['file.save']&&T.done['file.save'].ok&&T.done['file.save'].name==='sofuu-save.txt'),"
                  "clipSet:!!(T.done['clipboard.set']&&T.done['clipboard.set'].bytes===5),"
                  "clipGet:!!(T.done['clipboard.get']&&T.done['clipboard.get'].text==='hello'),"
                  "settingsGet:!!(T.done['settings.get']&&T.done['settings.get'].settings&&"
                  "T.done['settings.get'].settings.theme==='dark'),"
                  "settingsSet:!!(T.done['settings.set']&&T.done['settings.set'].ok===true),"
                  "device:!!(T.done['device.info']&&T.done['device.info'].model==='test-host'),"
                  "http:!!(T.done['http.request']&&T.done['http.request'].status===200),"
                  "lanDenied:!!(T.done['lan.request']&&T.done['lan.request'].ok===false&&"
                  "T.done['lan.request'].code==='E_CAP_DENIED'),"
                  "level:T.level,"
                  "emptyStore:!!(g.SofuuV2&&g.SofuuV2.sessions&&"
                  "g.SofuuV2.sessions.current().messages.length===0),"
                  "host:g.__v2.host};})()", &out) == SOFUU_OK && out != NULL,
              "host-action resolve probe failed");
        CHECK(out != NULL && strstr(out, "\"file\":true") != NULL,
              "file.pick pending callback did not resolve ok");
        CHECK(out != NULL && strstr(out, "\"mic\":true") != NULL,
              "mic.start pending callback did not resolve streaming");
        CHECK(out != NULL && strstr(out, "\"notify\":true") != NULL,
              "notify pending callback did not resolve delivered");
        CHECK(out != NULL && strstr(out, "\"models\":true") != NULL,
              "models.listLocal pending callback did not carry items");
        CHECK(out != NULL && strstr(out, "\"save\":true") != NULL,
              "file.save pending callback did not resolve path/name");
        CHECK(out != NULL && strstr(out, "\"clipSet\":true") != NULL,
              "clipboard.set pending callback lost the byte count");
        CHECK(out != NULL && strstr(out, "\"clipGet\":true") != NULL,
              "clipboard.get pending callback lost the text");
        CHECK(out != NULL && strstr(out, "\"settingsGet\":true") != NULL,
              "settings.get pending callback lost the settings object");
        CHECK(out != NULL && strstr(out, "\"settingsSet\":true") != NULL,
              "settings.set pending callback lost the count");
        CHECK(out != NULL && strstr(out, "\"device\":true") != NULL,
              "device.info pending callback lost the model");
        CHECK(out != NULL && strstr(out, "\"http\":true") != NULL,
              "http.request pending callback lost the status");
        CHECK(out != NULL && strstr(out, "\"lanDenied\":true") != NULL,
              "lan.request denied envelope did not reach the callback");
        CHECK(out != NULL && strstr(out, "\"level\":0.5") != NULL,
              "voice_amplitude event did not reach the JS listener");
        CHECK(out != NULL && strstr(out, "\"emptyStore\":true") != NULL,
              "Apple host still starts on the emulator sample store");
        CHECK(out != NULL && strstr(out, "\"host\":\"ios\"") != NULL,
              "Apple host identity was not seeded into __v2");
        sofuu_free(out);

        CHECK(sofuu_ui_detach_runtime(rt) == SOFUU_OK, "bridge detach failed");
        sofuu_ui_session_free(ui);
    }

    sofuu_rt_free(rt);
    free(macos_bundle);
    free(ios_bundle);

    if (failures != 0) {
        fprintf(stderr, "ui_v2_host_smoke: %d failure(s)\n", failures);
        return 1;
    }
    printf("ui_v2_host_smoke: OK (desktop + phone mount, resize, a11y, host bridge)\n");
    return 0;
}
