package main

import (
	"context"
	"fmt"
	"log"
	"net/http"
	"os"
	"time"

	"github.com/goloop/app"
	"github.com/goloop/mobilesam"
	"github.com/goloop/mobilesam/server"
	"github.com/goloop/opt/v2"
)

type args struct {
	Addr    string        `opt:"addr" def:":8000"`
	Encoder string        `opt:"encoder" def:"/models/encoder.onnx"`
	Decoder string        `opt:"decoder" def:"/models/decoder.onnx"`
	Threads int           `opt:"threads" def:"4"`
	Timeout time.Duration `opt:"timeout" def:"60s"`
}

func main() {
	if len(os.Args) == 2 && os.Args[1] == "healthcheck" {
		client := http.Client{Timeout: 3 * time.Second}
		res, err := client.Get("http://127.0.0.1:8000/health")
		if err != nil {
			os.Exit(1)
		}
		defer res.Body.Close()
		if res.StatusCode != http.StatusOK {
			os.Exit(1)
		}
		return
	}
	if err := run(); err != nil {
		log.Fatal(err)
	}
}
func run() error {
	var flags args
	if err := opt.Unmarshal(&flags); err != nil {
		return err
	}
	engine, err := mobilesam.New(flags.Encoder, flags.Decoder, flags.Threads)
	if err != nil {
		return err
	}
	defer engine.Close()
	secret, development := os.Getenv("SEGMENT_SECRET"), os.Getenv("APP_ENV") == "dev"
	handler, err := server.New(engine, server.Options{Secret: secret, Development: development, Timeout: flags.Timeout})
	if err != nil {
		return fmt.Errorf("segment configuration: %w", err)
	}
	if development && secret == "" {
		log.Print("development mode: the segmentation endpoint has no shared secret")
	}
	service := app.New("segment", app.WithShutdownTimeout(10*time.Second))
	service.Use(app.HTTPServer("http", &http.Server{Addr: flags.Addr, Handler: handler, ReadHeaderTimeout: 5 * time.Second, ReadTimeout: 20 * time.Second, WriteTimeout: flags.Timeout + 10*time.Second, IdleTimeout: 30 * time.Second, MaxHeaderBytes: 16 * 1024}))
	return service.Run(context.Background())
}
