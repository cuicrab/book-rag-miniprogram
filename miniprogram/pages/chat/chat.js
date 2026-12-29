// 最小可运行骨架：先走非流式 /api/chat。
// TODO(第 7 周)：改为 /api/chat/stream，wx.request({ enableChunked: true, responseType: "arraybuffer",
//   enableHttp2: false }) + onChunkReceived + TextDecoder 增量解码（按空行切事件、处理半包粘包）。
const app = getApp();
let seq = 0;

Page({
  data: { messages: [], input: "", sending: false, scrollTo: "" },

  onInput(e) {
    this.setData({ input: e.detail.value });
  },

  onSend() {
    const query = this.data.input.trim();
    if (!query || this.data.sending) return;
    const messages = this.data.messages.concat({ id: ++seq, role: "user", content: query, citations: [] });
    this.setData({ messages, input: "", sending: true, scrollTo: `msg-${messages.length - 1}` });

    wx.request({
      url: `${app.globalData.apiBase}/api/chat`,
      method: "POST",
      data: { query, session_id: this.sessionId, book_id: this.data.bookId || null },
      success: (res) => {
        const d = res.data || {};
        this.sessionId = d.session_id || this.sessionId;
        this.appendAssistant(d.answer || "（无回答）", d.citations || []);
      },
      fail: () => {
        this.appendAssistant("请求失败：请确认后端已启动，开发者工具已关闭域名校验。", []);
      },
      complete: () => this.setData({ sending: false }),
    });
  },

  appendAssistant(content, citations) {
    const messages = this.data.messages.concat({ id: ++seq, role: "assistant", content, citations });
    this.setData({ messages, scrollTo: `msg-${messages.length - 1}` });
  },
});
